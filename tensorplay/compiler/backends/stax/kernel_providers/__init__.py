"""Fork-free kernel provider capability negotiation for Stax.

Allows Stax to negotiate the strongest available kernel lowering substrate
(optional TLE extensions, CuTeDSL, TileLang, stock/vendor Triton, or static
C++20 edge micro-tensors) based on declared atomic capabilities and active
hardware, without forking external compiler trees.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .base import KernelProvider, ProviderSelection
from .dsl_kernels import (
    CuTeDSLTileProvider,
    HAS_CUTEDSL,
    HAS_TILELANG,
    MegaOpTileProvider,
    TileConfig,
    TileKernelSpec,
    TileLangTileProvider,
    TileProvider,
    TritonTileProvider,
    cutedsl_silu_and_mul,
    dispatch_tile_kernel,
    emit_cutedsl_sm90_wgmma_template,
    list_tile_providers,
    register_tile_provider,
    resolve_tile_provider,
    select_analytical_tile_config,
    tilelang_bf16_gemm,
    tilelang_swiglu_gemm,
    unregister_tile_provider,
)
from .providers import (
    CuTeDSLKernelProvider,
    EdgeCppKernelProvider,
    TileLangKernelProvider,
    TritonKernelProvider,
)
from .tle_provider import (
    TleKernelProvider,
    emit_tle_moe_align_source,
    emit_tle_pipelined_attention_source,
    emit_tle_remote_allreduce_source,
    get_native_raw_stream,
    has_tle_primitives,
    probe_tle_capabilities,
)
from ..target_registry import TargetSpec, detect_active_target


_PROVIDERS: dict[str, KernelProvider] = {}


def register_kernel_provider(provider: KernelProvider) -> None:
    """Register a kernel provider into the negotiation table."""
    _PROVIDERS[provider.name] = provider


def _ensure_builtin_providers() -> None:
    if _PROVIDERS:
        return
    for provider in (
        TleKernelProvider(),
        CuTeDSLKernelProvider(),
        TileLangKernelProvider(),
        TritonKernelProvider(),
        EdgeCppKernelProvider(),
    ):
        register_kernel_provider(provider)


def list_kernel_providers() -> tuple[KernelProvider, ...]:
    """Return all registered kernel providers sorted by descending priority."""
    _ensure_builtin_providers()
    return tuple(sorted(_PROVIDERS.values(), key=lambda p: (-p.priority, p.name)))


def negotiate_kernel_provider(
    required_capabilities: tuple[str, ...] | list[str] = (),
    *,
    target: TargetSpec | None = None,
    preferred: str | None = None,
) -> ProviderSelection:
    """Select the highest-priority available provider satisfying requirements.

    Falls back cleanly with structured reasons when optional high-level
    substrates (such as TLE or CuTeDSL) are unavailable on the current host.
    """
    _ensure_builtin_providers()
    resolved_target = target or detect_active_target()
    reqs = tuple(required_capabilities)
    providers = list(list_kernel_providers())
    if preferred is not None and preferred in _PROVIDERS:
        pref_obj = _PROVIDERS[preferred]
        providers = [pref_obj] + [p for p in providers if p.name != preferred]

    rejected: dict[str, str] = {}
    best_partial: tuple[int, KernelProvider, tuple[str, ...]] | None = None

    for provider in providers:
        if not provider.is_available(resolved_target):
            rejected[provider.name] = "unavailable_on_host_or_target"
            continue
        caps = provider.capabilities(resolved_target)
        missing = caps.missing(*reqs)
        if not missing:
            return ProviderSelection(
                provider=provider,
                target=resolved_target,
                required=reqs,
                matched=True,
                missing=(),
                rejected=rejected,
            )
        rejected[provider.name] = f"missing:{','.join(missing)}"
        matched_count = len(reqs) - len(missing)
        if best_partial is None or matched_count > best_partial[0]:
            best_partial = (matched_count, provider, missing)

    if best_partial is not None:
        _, provider, missing = best_partial
        return ProviderSelection(
            provider=provider,
            target=resolved_target,
            required=reqs,
            matched=False,
            missing=missing,
            rejected=rejected,
        )

    raise RuntimeError(
        f"no kernel provider available for target {resolved_target.name!r}: {rejected}"
    )


def summarize_providers(target: TargetSpec | None = None) -> dict[str, Any]:
    """Return a machine-readable snapshot of all providers on the target."""
    _ensure_builtin_providers()
    resolved = target or detect_active_target()
    return {
        "target": resolved.to_dict(),
        "providers": [p.describe(resolved) for p in list_kernel_providers()],
    }


__all__ = [
    "CuTeDSLKernelProvider",
    "CuTeDSLTileProvider",
    "EdgeCppKernelProvider",
    "HAS_CUTEDSL",
    "HAS_TILELANG",
    "KernelProvider",
    "MegaOpTileProvider",
    "ProviderSelection",
    "TileConfig",
    "TileKernelSpec",
    "TileLangKernelProvider",
    "TileLangTileProvider",
    "TileProvider",
    "TleKernelProvider",
    "TritonKernelProvider",
    "TritonTileProvider",
    "cutedsl_silu_and_mul",
    "dispatch_tile_kernel",
    "emit_cutedsl_sm90_wgmma_template",
    "emit_tle_moe_align_source",
    "emit_tle_pipelined_attention_source",
    "emit_tle_remote_allreduce_source",
    "get_native_raw_stream",
    "has_tle_primitives",
    "list_kernel_providers",
    "list_tile_providers",
    "negotiate_kernel_provider",
    "probe_tle_capabilities",
    "register_kernel_provider",
    "register_tile_provider",
    "resolve_tile_provider",
    "select_analytical_tile_config",
    "summarize_providers",
    "tilelang_bf16_gemm",
    "tilelang_swiglu_gemm",
    "unregister_tile_provider",
]
