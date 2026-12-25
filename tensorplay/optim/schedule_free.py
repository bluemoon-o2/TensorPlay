# mypy: allow-untyped-defs
"""Implementation of Schedule-Free AdamW (AdamWScheduleFree)."""

from __future__ import annotations

import math
from collections.abc import MutableMapping

import tensorplay as tp
from tensorplay import Tensor
from tensorplay.utils._foreach_utils import _group_tensors_by_device_and_dtype

from ._utils import foreach_enabled, scalar_value, zeros_like
from .optimizer import Optimizer, _to_scalar

__all__ = ["AdamWScheduleFree"]


class AdamWScheduleFree(Optimizer):
    r"""Schedule-Free AdamW optimizer with iterate averaging.

    Replaces explicit learning-rate decay schedules with a primal-dual iterate
    averaging scheme maintaining three sequences:

    * :math:`z_k`: base gradient iterate (stored in ``state[p]["z"]``),
    * :math:`x_k`: weighted running average used for evaluation,
    * :math:`y_k = (1 - \beta_1) z_k + \beta_1 x_k`: interpolated iterate where
      gradients are evaluated during training.

    Parameters live at :math:`y_k` in training mode (default upon construction)
    and are swapped in-place to :math:`x_k` when :meth:`eval` is called; calling
    :meth:`train` restores :math:`y_k` before subsequent training steps.

    Args:
        params: Iterable of parameters or dicts defining parameter groups.
        lr: Peak learning rate (default: ``0.0025``).
        betas: Coefficients ``(beta1, beta2)`` where ``beta1`` controls
            interpolation between ``z`` and ``x`` (must satisfy ``0 < beta1 < 1``)
            and ``beta2`` is the exponential decay rate for squared gradients
            (default: ``(0.9, 0.999)``).
        eps: Numerical stability constant added to the denominator
            (default: ``1e-8``).
        weight_decay: Decoupled weight decay coefficient (default: ``0.0``).
        warmup_steps: Number of linear learning-rate warmup steps (default: ``0``).
        r: Polynomial iterate-averaging exponent (default: ``0.0``).
        weight_lr_power: Learning-rate weighting exponent for iterate averaging
            (default: ``2.0``).
        decay_at_y: If ``True`` (default), apply decoupled weight decay at the
            training iterate :math:`y_k`; otherwise apply it at :math:`z_k`.
        foreach: Whether to use the multi-tensor foreach fast path. When ``None``
            (default), automatically enabled for CUDA parameter groups.
    """

    def __init__(
        self,
        params,
        lr: float | Tensor = 0.0025,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        warmup_steps: int = 0,
        r: float = 0.0,
        weight_lr_power: float = 2.0,
        *,
        decay_at_y: bool = True,
        foreach: bool | None = None,
    ) -> None:
        if isinstance(lr, Tensor) and lr.numel() != 1:
            raise ValueError("Tensor lr must be 1-element")
        if scalar_value(lr, "lr") < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not isinstance(betas, (tuple, list)) or len(betas) != 2:
            raise ValueError(f"betas must be a pair of floats, got {betas!r}")
        if not 0.0 < scalar_value(betas[0], "beta1") < 1.0:
            raise ValueError(
                f"Invalid beta parameter at index 0 (must be in (0, 1)): {betas[0]}"
            )
        if not 0.0 <= scalar_value(betas[1], "beta2") < 1.0:
            raise ValueError(
                f"Invalid beta parameter at index 1 (must be in [0, 1)): {betas[1]}"
            )
        if scalar_value(eps, "eps") < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if scalar_value(weight_decay, "weight_decay") < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if not isinstance(warmup_steps, int) or isinstance(warmup_steps, bool) or warmup_steps < 0:
            raise ValueError(f"warmup_steps must be a non-negative integer, got {warmup_steps}")
        if r < 0.0:
            raise ValueError(f"Invalid r value (must be >= 0): {r}")
        if weight_lr_power < 0.0:
            raise ValueError(
                f"Invalid weight_lr_power value (must be >= 0): {weight_lr_power}"
            )

        defaults = {
            "lr": lr,
            "betas": (float(betas[0]), float(betas[1])),
            "eps": float(eps),
            "weight_decay": float(weight_decay),
            "warmup_steps": int(warmup_steps),
            "r": float(r),
            "weight_lr_power": float(weight_lr_power),
            "decay_at_y": bool(decay_at_y),
            "foreach": foreach,
            "k": 0,
            "lr_max": -1.0,
            "weight_sum": 0.0,
            "train_mode": True,
        }
        super().__init__(params, defaults)

    def __setstate__(self, state) -> None:
        super().__setstate__(state)
        for group in self.param_groups:
            group.setdefault("warmup_steps", 0)
            group.setdefault("r", 0.0)
            group.setdefault("weight_lr_power", 2.0)
            group.setdefault("decay_at_y", True)
            group.setdefault("foreach", None)
            group.setdefault("k", 0)
            group.setdefault("lr_max", -1.0)
            group.setdefault("weight_sum", 0.0)
            group.setdefault("train_mode", True)

    def _swap_mode(self, target_train_mode: bool) -> None:
        for group in self.param_groups:
            if group["train_mode"] == target_train_mode:
                continue
            beta1 = group["betas"][0]
            weight = (1.0 - beta1) if target_train_mode else (1.0 - 1.0 / beta1)
            params: list[Tensor] = []
            zs: list[Tensor] = []
            for p in group["params"]:
                state = self.state.get(p)
                if state and "z" in state:
                    params.append(p)
                    zs.append(state["z"])
            if params:
                if foreach_enabled(group, params):
                    grouped = _group_tensors_by_device_and_dtype([params, zs])
                    for (dev_params, dev_zs), _ in grouped.values():
                        tp._foreach_lerp_(dev_params, dev_zs, weight)
                else:
                    for p, z in zip(params, zs):
                        p.lerp_(z, weight=weight)
            group["train_mode"] = target_train_mode

    @tp.no_grad()
    def eval(self) -> None:
        """Switch parameters in-place from the training iterate ``y`` to the eval iterate ``x``."""
        self._swap_mode(False)

    @tp.no_grad()
    def train(self) -> None:
        """Switch parameters in-place from the eval iterate ``x`` back to the training iterate ``y``."""
        self._swap_mode(True)

    def _init_group(
        self,
        group: MutableMapping,
        params_with_grad: list[Tensor],
        grads: list[Tensor],
        zs: list[Tensor],
        exp_avg_sqs: list[Tensor],
    ) -> None:
        for p in group["params"]:
            if p.grad is None:
                continue
            if tp.is_complex(p):
                raise RuntimeError(
                    "AdamWScheduleFree does not support complex parameters"
                )
            if p.grad.is_sparse:
                raise RuntimeError(
                    "AdamWScheduleFree does not support sparse gradients"
                )

            params_with_grad.append(p)
            grads.append(p.grad)

            state = self.state[p]
            if "z" not in state:
                state["z"] = p.detach().clone()
                state["exp_avg_sq"] = zeros_like(p)
            zs.append(state["z"])
            exp_avg_sqs.append(state["exp_avg_sq"])

    @tp.no_grad()
    def step(self, closure=None):
        """Perform a single Schedule-Free AdamW optimization step."""
        loss = None
        if closure is not None:
            with tp.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if not group["train_mode"]:
                raise RuntimeError(
                    "AdamWScheduleFree.step() called in eval mode; "
                    "call optimizer.train() before computing gradients and stepping."
                )

            params_with_grad: list[Tensor] = []
            grads: list[Tensor] = []
            zs: list[Tensor] = []
            exp_avg_sqs: list[Tensor] = []
            self._init_group(group, params_with_grad, grads, zs, exp_avg_sqs)
            if not params_with_grad:
                continue

            eps = group["eps"]
            beta1, beta2 = group["betas"]
            weight_decay = group["weight_decay"]
            decay_at_y = group["decay_at_y"]
            k = group["k"]
            warmup_steps = group["warmup_steps"]
            r = group["r"]
            weight_lr_power = group["weight_lr_power"]

            sched = (k + 1) / warmup_steps if k < warmup_steps else 1.0
            bias_correction2 = 1.0 - beta2 ** (k + 1)
            sqrt_bc2 = math.sqrt(bias_correction2)
            base_lr = _to_scalar(group["lr"])
            effective_lr = base_lr * sched

            lr_max = max(effective_lr, group["lr_max"])
            group["lr_max"] = lr_max

            weight = ((k + 1) ** r) * (lr_max ** weight_lr_power)
            weight_sum = group["weight_sum"] + weight
            group["weight_sum"] = weight_sum
            ckp1 = weight / weight_sum if weight_sum > 0.0 else 0.0

            y_step_scale = effective_lr * (1.0 - beta1 * (1.0 - ckp1))

            if foreach_enabled(group, params_with_grad):
                _multi_tensor_schedule_free_adamw(
                    params_with_grad,
                    grads,
                    zs,
                    exp_avg_sqs,
                    beta2=beta2,
                    eps=eps,
                    sqrt_bc2=sqrt_bc2,
                    lr=effective_lr,
                    y_step_scale=y_step_scale,
                    ckp1=ckp1,
                    weight_decay=weight_decay,
                    decay_at_y=decay_at_y,
                )
            else:
                _single_tensor_schedule_free_adamw(
                    params_with_grad,
                    grads,
                    zs,
                    exp_avg_sqs,
                    beta2=beta2,
                    eps=eps,
                    sqrt_bc2=sqrt_bc2,
                    lr=effective_lr,
                    y_step_scale=y_step_scale,
                    ckp1=ckp1,
                    weight_decay=weight_decay,
                    decay_at_y=decay_at_y,
                )

            group["k"] = k + 1

        return loss


def _single_tensor_schedule_free_adamw(
    params: list[Tensor],
    grads: list[Tensor],
    zs: list[Tensor],
    exp_avg_sqs: list[Tensor],
    *,
    beta2: float,
    eps: float,
    sqrt_bc2: float,
    lr: float,
    y_step_scale: float,
    ckp1: float,
    weight_decay: float,
    decay_at_y: bool,
) -> None:
    for param, grad, z, exp_avg_sq in zip(params, grads, zs, exp_avg_sqs):
        exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
        denom = (exp_avg_sq.sqrt() / sqrt_bc2).add_(eps)
        update = grad / denom
        if weight_decay != 0.0:
            decay_ref = param if decay_at_y else z
            update.add_(decay_ref, alpha=weight_decay)

        # Maintain y_{k+1} = (1 - beta1) * z_{k+1} + beta1 * x_{k+1} in-place.
        param.lerp_(z, weight=ckp1)
        param.add_(update, alpha=-y_step_scale)
        z.add_(update, alpha=-lr)


def _multi_tensor_schedule_free_adamw(
    params: list[Tensor],
    grads: list[Tensor],
    zs: list[Tensor],
    exp_avg_sqs: list[Tensor],
    *,
    beta2: float,
    eps: float,
    sqrt_bc2: float,
    lr: float,
    y_step_scale: float,
    ckp1: float,
    weight_decay: float,
    decay_at_y: bool,
) -> None:
    if not params:
        return
    grouped = _group_tensors_by_device_and_dtype([params, grads, zs, exp_avg_sqs])
    for (dev_params, dev_grads, dev_zs, dev_exp_avg_sqs), _ in grouped.values():
        tp._foreach_mul_(dev_exp_avg_sqs, beta2)
        tp._foreach_addcmul_(dev_exp_avg_sqs, dev_grads, dev_grads, value=1.0 - beta2)
        denom = tp._foreach_sqrt(dev_exp_avg_sqs)
        tp._foreach_div_(denom, sqrt_bc2)
        tp._foreach_add_(denom, eps)
        updates = tp._foreach_div(dev_grads, denom)
        if weight_decay != 0.0:
            decay_refs = dev_params if decay_at_y else dev_zs
            tp._foreach_add_(updates, decay_refs, alpha=weight_decay)
        tp._foreach_lerp_(dev_params, dev_zs, ckp1)
        tp._foreach_add_(dev_params, updates, alpha=-y_step_scale)
        tp._foreach_add_(dev_zs, updates, alpha=-lr)
