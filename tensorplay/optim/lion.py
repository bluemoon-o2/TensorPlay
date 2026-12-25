# mypy: allow-untyped-defs
"""Implementation of the Lion (EvoLved Sign Momentum) optimizer."""

from __future__ import annotations

from collections.abc import MutableMapping

import tensorplay as tp
from tensorplay import Tensor
from tensorplay.utils._foreach_utils import _group_tensors_by_device_and_dtype

from ._utils import foreach_enabled, scalar_value, zeros_like
from .optimizer import Optimizer, _disable_capture_if_unsupported, _to_scalar

__all__ = ["Lion", "lion"]


class Lion(Optimizer):
    r"""Implements the Lion (EvoLved Sign Momentum) algorithm.

    .. math::
       \begin{aligned}
            &\textbf{for } t = 1 \dots T: \\
            &\quad g_t \leftarrow \nabla_{\theta} f_t(\theta_{t-1}) \\
            &\quad \theta_t \leftarrow \theta_{t-1} - \gamma \lambda \theta_{t-1}
                \quad \text{(decoupled weight decay)} \\
            &\quad c_t \leftarrow \beta_1 m_{t-1} + (1 - \beta_1) g_t \\
            &\quad \theta_t \leftarrow \theta_t - \gamma \operatorname{sign}(c_t) \\
            &\quad m_t \leftarrow \beta_2 m_{t-1} + (1 - \beta_2) g_t
       \end{aligned}

    Args:
        params: Iterable of parameters or dicts defining parameter groups.
        lr: Learning rate (default: ``1e-4``). Because Lion produces unit-magnitude
            elementwise updates via ``sign``, typical learning rates are 3x-10x
            smaller than for AdamW.
        betas: Coefficients ``(beta1, beta2)`` used for computing the update
            interpolation and momentum running average (default: ``(0.9, 0.99)``).
        weight_decay: Decoupled weight decay coefficient (default: ``0.0``).
        maximize: Maximize the objective with respect to the params instead of
            minimizing (default: ``False``).
        foreach: Whether to use the multi-tensor foreach fast path. When ``None``
            (default), automatically enabled for CUDA parameter groups.
    """

    def __init__(
        self,
        params,
        lr: float | Tensor = 1e-4,
        betas: tuple[float, float] = (0.9, 0.99),
        weight_decay: float = 0.0,
        *,
        maximize: bool = False,
        foreach: bool | None = None,
    ) -> None:
        if isinstance(lr, Tensor) and lr.numel() != 1:
            raise ValueError("Tensor lr must be 1-element")
        if scalar_value(lr, "lr") < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not isinstance(betas, (tuple, list)) or len(betas) != 2:
            raise ValueError(f"betas must be a pair of floats, got {betas!r}")
        if not 0.0 <= scalar_value(betas[0], "beta1") < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= scalar_value(betas[1], "beta2") < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        if scalar_value(weight_decay, "weight_decay") < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")

        defaults = {
            "lr": lr,
            "betas": (float(betas[0]), float(betas[1])),
            "weight_decay": float(weight_decay),
            "maximize": bool(maximize),
            "foreach": foreach,
        }
        super().__init__(params, defaults)

    def __setstate__(self, state) -> None:
        super().__setstate__(state)
        for group in self.param_groups:
            group.setdefault("maximize", False)
            group.setdefault("foreach", None)

    def _init_group(
        self,
        group: MutableMapping,
        params_with_grad: list[Tensor],
        grads: list[Tensor],
        exp_avgs: list[Tensor],
    ) -> None:
        for p in group["params"]:
            if p.grad is None:
                continue
            if tp.is_complex(p):
                raise RuntimeError("Lion does not support complex parameters")
            if p.grad.is_sparse:
                raise RuntimeError("Lion does not support sparse gradients")

            params_with_grad.append(p)
            grads.append(p.grad)

            state = self.state[p]
            if "exp_avg" not in state:
                state["exp_avg"] = zeros_like(p)
            exp_avgs.append(state["exp_avg"])

    @tp.no_grad()
    def step(self, closure=None):
        """Perform a single optimization step."""
        loss = None
        if closure is not None:
            with tp.enable_grad():
                loss = closure()

        for group in self.param_groups:
            params_with_grad: list[Tensor] = []
            grads: list[Tensor] = []
            exp_avgs: list[Tensor] = []

            self._init_group(group, params_with_grad, grads, exp_avgs)
            if not params_with_grad:
                continue

            beta1, beta2 = group["betas"]
            use_foreach = foreach_enabled(group, params_with_grad)
            lion(
                params_with_grad,
                grads,
                exp_avgs,
                beta1=beta1,
                beta2=beta2,
                lr=group["lr"],
                weight_decay=group["weight_decay"],
                maximize=group["maximize"],
                foreach=use_foreach,
            )

        return loss


def _single_tensor_lion(
    params: list[Tensor],
    grads: list[Tensor],
    exp_avgs: list[Tensor],
    *,
    beta1: float,
    beta2: float,
    lr: float | Tensor,
    weight_decay: float,
    maximize: bool,
) -> None:
    lr_val = _to_scalar(lr)
    for param, grad, exp_avg in zip(params, grads, exp_avgs):
        if maximize:
            grad = -grad
        if weight_decay != 0.0:
            param.mul_(1.0 - lr_val * weight_decay)
        update = exp_avg.lerp(grad, 1.0 - beta1).sign_()
        param.add_(update, alpha=-lr_val)
        exp_avg.lerp_(grad, 1.0 - beta2)


def _multi_tensor_lion(
    params: list[Tensor],
    grads: list[Tensor],
    exp_avgs: list[Tensor],
    *,
    beta1: float,
    beta2: float,
    lr: float | Tensor,
    weight_decay: float,
    maximize: bool,
) -> None:
    if not params:
        return
    lr_val = _to_scalar(lr)
    grouped = _group_tensors_by_device_and_dtype([params, grads, exp_avgs])
    for (device_params, device_grads, device_exp_avgs), _ in grouped.values():
        if maximize:
            device_grads = tp._foreach_neg(device_grads)
        if weight_decay != 0.0:
            tp._foreach_mul_(device_params, 1.0 - lr_val * weight_decay)
        updates = tp._foreach_lerp(device_exp_avgs, device_grads, 1.0 - beta1)
        tp._foreach_sign_(updates)
        tp._foreach_add_(device_params, updates, alpha=-lr_val)
        tp._foreach_lerp_(device_exp_avgs, device_grads, 1.0 - beta2)


@_disable_capture_if_unsupported(single_tensor_fn=_single_tensor_lion)
def lion(
    params: list[Tensor],
    grads: list[Tensor],
    exp_avgs: list[Tensor],
    *,
    beta1: float,
    beta2: float,
    lr: float | Tensor,
    weight_decay: float,
    maximize: bool = False,
    foreach: bool | None = None,
) -> None:
    """Functional API that performs the Lion parameter update."""
    if foreach is None:
        foreach = bool(params) and all(p.is_cuda for p in params)

    func = _multi_tensor_lion if foreach else _single_tensor_lion
    func(
        params,
        grads,
        exp_avgs,
        beta1=beta1,
        beta2=beta2,
        lr=lr,
        weight_decay=weight_decay,
        maximize=maximize,
    )
