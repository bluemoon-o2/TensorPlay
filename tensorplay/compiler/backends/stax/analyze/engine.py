"""High-level entrypoints for Stax 3-tier static analysis (schedule, TTGIR, CUBIN)."""

from __future__ import annotations

from pathlib import Path
import tempfile
from typing import Any

from ..target_registry import TargetSpec, detect_active_target
from .cubin_rules import (
    analyze_cubin_file,
    evaluate_cubin_programs,
    parse_amdgcn_text,
    parse_llir_text,
    parse_ptx_text,
)
from .model import AnalysisDocument
from .schedule_rules import analyze_schedule
from .ttgir_rules import analyze_ttgir_file, analyze_ttgir_text


def analyze_compiled_triton_kernel(
    compiled_kernel: Any,
    *,
    target: TargetSpec | None = None,
) -> dict[str, AnalysisDocument]:
    """Inspect a live Triton ``CompiledKernel`` across both TTGIR and CUBIN/PTX tiers."""
    resolved_target = target or detect_active_target()
    asm = getattr(compiled_kernel, "asm", {}) or {}
    meta_obj = getattr(compiled_kernel, "metadata", None)
    meta: dict[str, Any] = {}
    if meta_obj is not None:
        if hasattr(meta_obj, "_asdict"):
            meta = dict(meta_obj._asdict())
        elif isinstance(meta_obj, dict):
            meta = dict(meta_obj)
        else:
            for attr in ("name", "num_warps", "shared", "target"):
                if hasattr(meta_obj, attr):
                    meta[attr] = getattr(meta_obj, attr)
    sym = str(meta.get("name", getattr(compiled_kernel, "name", "triton_kernel")))
    num_warps = int(meta.get("num_warps", 4) or 4)
    if hasattr(compiled_kernel, "n_regs"):
        meta["n_regs"] = int(compiled_kernel.n_regs)
    if hasattr(compiled_kernel, "n_spills"):
        meta["n_spills"] = int(compiled_kernel.n_spills)

    docs: dict[str, AnalysisDocument] = {}
    ttgir = asm.get("ttgir")
    if isinstance(ttgir, str) and ttgir:
        docs["ttgir"] = analyze_ttgir_text(ttgir, symbol=sym, target=resolved_target)

    cubin = asm.get("cubin")
    if isinstance(cubin, (bytes, bytearray)) and cubin:
        with tempfile.TemporaryDirectory(prefix="stax_cubin_") as tmpdir:
            cubin_path = Path(tmpdir) / f"{sym}.cubin"
            cubin_path.write_bytes(bytes(cubin))
            docs["cubin"] = analyze_cubin_file(
                cubin_path, metadata=meta, target=resolved_target
            )
    elif isinstance(asm.get("ptx"), str) and asm["ptx"]:
        rec = parse_ptx_text(asm["ptx"], default_symbol=sym)
        rec["registers"] = meta.get("n_regs")
        rec["shared_memory_bytes"] = int(meta.get("shared", 0) or 0)
        docs["cubin"] = evaluate_cubin_programs(
            [rec],
            target=resolved_target,
            num_warps=num_warps,
            subject_meta={"source": "ptx"},
        )
    elif (
        (isinstance(asm.get("llir"), str) and asm["llir"])
        or (isinstance(asm.get("amdgcn"), str) and asm["amdgcn"])
        or any(
            isinstance(asm.get(k), (bytes, bytearray)) and asm[k]
            for k in ("hcfatbin", "mcfatbin", "hsaco")
        )
    ):
        llir_text = asm.get("llir") if isinstance(asm.get("llir"), str) else ""
        amdgcn_text = asm.get("amdgcn") if isinstance(asm.get("amdgcn"), str) else ""
        if amdgcn_text:
            rec = parse_amdgcn_text(amdgcn_text, default_symbol=sym)
            if llir_text:
                llir_rec = parse_llir_text(llir_text, default_symbol=sym)
                for k in ("ld_global_128", "ld_global_64", "ld_global_32_or_less", "bar_sync_count"):
                    if rec.get(k, 0) == 0 and llir_rec.get(k, 0) > 0:
                        rec[k] = llir_rec[k]
        else:
            rec = parse_llir_text(llir_text, default_symbol=sym)
        if meta.get("n_regs") is not None:
            rec["registers"] = meta.get("n_regs")
        if meta.get("shared"):
            rec["shared_memory_bytes"] = int(meta.get("shared", 0) or 0)
        spills = int(meta.get("n_spills", 0) or 0)
        if spills > 0:
            rec["stack_frame_bytes"] = max(int(rec.get("stack_frame_bytes", 0)), spills * 4)
        bin_kind = next(
            (k for k in ("hcfatbin", "mcfatbin", "hsaco") if asm.get(k)),
            "amdgcn" if amdgcn_text else "llir",
        )
        src_parts = [bin_kind]
        if amdgcn_text and bin_kind != "amdgcn":
            src_parts.append("amdgcn")
        if llir_text and bin_kind != "llir":
            src_parts.append("llir")
        docs["cubin"] = evaluate_cubin_programs(
            [rec],
            target=resolved_target,
            num_warps=num_warps,
            subject_meta={"source": "+".join(src_parts)},
        )
    return docs


def analyze_cache_directory(
    directory: str | Path,
    *,
    target: TargetSpec | None = None,
) -> dict[str, list[AnalysisDocument]]:
    """Scan a Triton or Stax cache directory for `.ttgir` and `.cubin` artifacts."""
    root = Path(directory)
    resolved_target = target or detect_active_target()
    ttgir_docs: list[AnalysisDocument] = []
    cubin_docs: list[AnalysisDocument] = []

    for ttgir_path in sorted(root.rglob("*.ttgir")):
        if "__grp__" in ttgir_path.name:
            continue
        ttgir_docs.append(analyze_ttgir_file(ttgir_path, target=resolved_target))

    for cubin_path in sorted(root.rglob("*.cubin")):
        if "__grp__" in cubin_path.name:
            continue
        cubin_docs.append(analyze_cubin_file(cubin_path, target=resolved_target))

    for amdgcn_path in sorted(root.rglob("*.amdgcn")):
        if "__grp__" in amdgcn_path.name:
            continue
        rec = parse_amdgcn_text(
            amdgcn_path.read_text(encoding="utf-8", errors="ignore"),
            default_symbol=amdgcn_path.stem,
        )
        cubin_docs.append(
            evaluate_cubin_programs(
                [rec],
                target=resolved_target,
                subject_meta={"source": "amdgcn", "path": str(amdgcn_path)},
            )
        )

    return {"ttgir": ttgir_docs, "cubin": cubin_docs}


__all__ = [
    "analyze_cache_directory",
    "analyze_compiled_triton_kernel",
    "analyze_cubin_file",
    "analyze_schedule",
    "analyze_ttgir_file",
    "analyze_ttgir_text",
]
