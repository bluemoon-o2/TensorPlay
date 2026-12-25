# mypy: allow-untyped-defs
"""Public flex_attention API delegating to block-sparse omni_attention."""

from __future__ import annotations

from typing import overload

from tensorplay import Tensor

from .omni_attention import (
    AuxOutput,
    AuxRequest,
    BlockMask,
    OmniKernelOptions,
    _mask_mod_signature,
    _score_mod_signature,
    and_masks,
    create_block_mask,
    create_mask,
    noop_mask,
    omni_attention,
    or_masks,
)

__all__ = [
    "BlockMask",
    "flex_attention",
    "AuxOutput",
    "AuxRequest",
    "FlexKernelOptions",
    "create_block_mask",
    "create_mask",
    "or_masks",
    "and_masks",
    "noop_mask",
]

FlexKernelOptions = OmniKernelOptions


@overload
def flex_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    score_mod: _score_mod_signature | None = ...,
    block_mask: BlockMask | None = ...,
    scale: float | None = ...,
    enable_gqa: bool = ...,
    kernel_options: FlexKernelOptions | None = ...,
    *,
    return_aux: None = ...,
) -> Tensor: ...


@overload
def flex_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    score_mod: _score_mod_signature | None = ...,
    block_mask: BlockMask | None = ...,
    scale: float | None = ...,
    enable_gqa: bool = ...,
    kernel_options: FlexKernelOptions | None = ...,
    *,
    return_aux: AuxRequest,
) -> tuple[Tensor, AuxOutput]: ...


def flex_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    score_mod: _score_mod_signature | None = None,
    block_mask: BlockMask | None = None,
    scale: float | None = None,
    enable_gqa: bool = False,
    kernel_options: FlexKernelOptions | None = None,
    *,
    return_aux: AuxRequest | None = None,
) -> Tensor | tuple[Tensor, AuxOutput]:
    r"""Scaled dot-product attention with arbitrary score modification and block-sparse masks.

    Delegates directly to :func:`tensorplay.nn.attention.omni_attention.omni_attention`
    for both eager execution and compiled lowering via :func:`tensorplay.compile`.

    Args:
        query: Query tensor of shape ``(B, Hq, L, E)``.
        key: Key tensor of shape ``(B, Hkv, S, E)``.
        value: Value tensor of shape ``(B, Hkv, S, Ev)``.
        score_mod: Optional callable ``(score, b, h, q_idx, kv_idx) -> score``.
        block_mask: Optional :class:`BlockMask` specifying block sparsity.
        scale: Optional softmax scale factor (defaults to ``E ** -0.5``).
        enable_gqa: Enable grouped-query attention broadcasting when ``Hq != Hkv``.
        kernel_options: Optional dictionary of kernel tuning options.
        return_aux: Optional :class:`AuxRequest` requesting auxiliary statistics
            such as log-sum-exp or max scores.

    Returns:
        Attention output tensor of shape ``(B, Hq, L, Ev)``, or a tuple
        ``(output, AuxOutput)`` when ``return_aux`` is provided.
    """
    if kernel_options is not None and "FORCE_USE_FLEX_ATTENTION" in kernel_options:
        normalized = dict(kernel_options)
        force_flex = normalized.pop("FORCE_USE_FLEX_ATTENTION")
        normalized.setdefault("FORCE_USE_OMNI_ATTENTION", force_flex)
        kernel_options = normalized  # type: ignore[assignment]
    return omni_attention(
        query,
        key,
        value,
        score_mod=score_mod,
        block_mask=block_mask,
        scale=scale,
        enable_gqa=enable_gqa,
        kernel_options=kernel_options,
        return_aux=return_aux,
    )
