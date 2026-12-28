"""CUBIN / SASS / PTX static bottleneck analysis (`nvidia-cubin-v1`).

Auto-discovers ``cuobjdump`` / ``nvdisasm`` from the active Triton or CUDA
installation, extracts register/stack/SMEM usage, spill instructions, global
load widths, TMA/barrier/PDL counts, and estimates SM occupancy against the
active ``TargetSpec``.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Mapping

from ..target_registry import TargetSpec, detect_active_target, get_target_spec
from .model import (
    AnalysisDocument,
    AnalysisFinding,
    RulePackSpec,
    RuleSpec,
    deduplicate_findings,
)


CUBIN_PACK = RulePackSpec(
    name="nvidia-cubin-v1",
    version="1.0",
    subject="cubin",
    description="Detects register spills, low occupancy, narrow global loads, and asymmetric PDL in SASS/PTX/CUBIN.",
    rules=(
        RuleSpec(
            name="cubin/register-spill",
            severity="warning",
            description="Kernel spills registers to local memory (non-zero stack frame or LDL/STL instructions).",
            remedy="Reduce live tile/accumulator footprints, lower maxnreg/block sizes, or split register-heavy stages.",
        ),
        RuleSpec(
            name="cubin/low-occupancy",
            severity="info",
            description="Theoretical occupancy is limited to 1 wave/SM by register pressure.",
            remedy="Tune num_warps or cap registers per thread to unlock 2+ resident waves per SM.",
        ),
        RuleSpec(
            name="cubin/narrow-global-loads",
            severity="info",
            description="Kernel issues many narrow (<=64-bit) global loads with no 128-bit vector or TMA bulk loads.",
            remedy="Ensure contiguous 16-byte alignment and vectorized load widths along the innermost axis.",
        ),
        RuleSpec(
            name="cubin/asymmetric-pdl",
            severity="info",
            description="PDL wait and launch_dependents instructions are unbalanced.",
            remedy="Verify producer/consumer PDL wave ordering so dependent launches overlap cleanly.",
        ),
    ),
)

_COMMENT_RE = re.compile(r"/\*.*?\*/|//[^\n]*", re.DOTALL)
_RES_RE = re.compile(r"\b(REG|STACK|SMEM|SHARED)\s*:\s*(\d+)")
_SASS_FUNC_RE = re.compile(r"(?im)^\s*Function\s*:?\s+([^\s:]+)\s*:?\s*$")
_SASS_OP_RE = re.compile(
    r"^\s*(?:/\*[0-9a-fA-F]+\*/\s*)?(?:@!?[A-Za-z0-9_.]+\s+)?([A-Za-z][A-Za-z0-9_.]*)"
)
_PTX_OP_RE = re.compile(
    r"^\s*(?:[\w.$]+:\s*)*(?:@!?[%\w.]+\s+)?([a-z]\w*(?:\.[\w:]+)*)(?=\s|$)"
)
_SM_RE = re.compile(r"(?:sm[_-]?|cuda:)(\d+)", re.IGNORECASE)


def find_cuobjdump() -> str | None:
    """Locate ``cuobjdump`` in PATH, Triton's NVIDIA backend, or CUDA toolkit."""
    direct = shutil.which("cuobjdump")
    if direct:
        return direct
    try:
        import triton

        cand = Path(triton.__file__).resolve().parent / "backends" / "nvidia" / "bin" / "cuobjdump"
        if cand.is_file():
            return str(cand)
    except Exception:
        pass
    for root in ("/usr/local/cuda/bin/cuobjdump",):
        if Path(root).is_file():
            return root
    return None


def _classify_ops(opcodes: list[str]) -> dict[str, Any]:
    ld_128 = 0
    ld_64 = 0
    ld_32 = 0
    local_loads = 0
    local_stores = 0
    tma_loads = 0
    bar_sync = 0
    mbarrier = 0
    pdl_wait = 0
    pdl_launch = 0
    first_pdl_launch_idx: int | None = None

    for idx, raw_op in enumerate(opcodes):
        op = raw_op.lower()
        if op.startswith(("ld.local", "ldl")):
            local_loads += 1
        elif op.startswith(("st.local", "stl")):
            local_stores += 1
        elif op.startswith(("cp.async.bulk", "utmaldg")):
            tma_loads += 1
        elif op.startswith(("ld.global", "ldg")):
            width = _infer_load_width_bits(op)
            if width >= 128:
                ld_128 += 1
            elif width == 64:
                ld_64 += 1
            else:
                ld_32 += 1
        elif op.startswith(("bar.sync", "barrier.sync", "bar.sync.aligned")):
            bar_sync += 1
        elif "mbarrier" in op:
            mbarrier += 1
        elif op.startswith(("griddepcontrol.wait", "acqbulk")):
            pdl_wait += 1
        elif op.startswith(
            ("griddepcontrol.launch_dependents", "griddepcontrol.launchdependents", "preexit")
        ):
            pdl_launch += 1
            if first_pdl_launch_idx is None:
                first_pdl_launch_idx = idx

    if first_pdl_launch_idx is None or not opcodes:
        pdl_pos = "none"
    else:
        ratio = first_pdl_launch_idx / float(len(opcodes))
        pdl_pos = "prologue" if ratio < 0.25 else ("epilogue" if ratio > 0.75 else "mid")

    return {
        "instruction_count": len(opcodes),
        "ld_global_128": ld_128,
        "ld_global_64": ld_64,
        "ld_global_32_or_less": ld_32,
        "local_loads": local_loads,
        "local_stores": local_stores,
        "tma_bulk_loads": tma_loads,
        "bar_sync_count": bar_sync,
        "mbarrier_count": mbarrier,
        "pdl_wait_count": pdl_wait,
        "pdl_launch_dependents_count": pdl_launch,
        "pdl_release_position": pdl_pos,
    }


def _infer_load_width_bits(op: str) -> int:
    if ".128" in op:
        return 128
    if ".64" in op:
        return 64
    vec = 1
    if ".v4" in op:
        vec = 4
    elif ".v2" in op:
        vec = 2
    elif ".v8" in op:
        vec = 8
    m = re.search(r"\.[busf](\d+)", op)
    elem = int(m.group(1)) if m else 32
    return elem * vec


def parse_sass_text(text: str, *, default_symbol: str = "kernel") -> list[dict[str, Any]]:
    """Parse `cuobjdump --dump-resource-usage --dump-sass` output."""
    resources: dict[str, dict[str, int]] = {}
    current_res_fn: str | None = None
    for line in text.splitlines():
        fn_m = re.search(r"Function\s+([^\s:]+)\s*:", line)
        if fn_m and "REG" not in line:
            current_res_fn = fn_m.group(1)
            resources.setdefault(current_res_fn, {})
        for kind, val in _RES_RE.findall(line):
            key = current_res_fn or default_symbol
            bucket = resources.setdefault(key, {})
            if kind == "REG":
                bucket["registers"] = int(val)
            elif kind == "STACK":
                bucket["stack_frame_bytes"] = int(val)
            elif kind in ("SMEM", "SHARED"):
                bucket["shared_memory_bytes"] = int(val)

    # Split SASS instruction bodies by Function headers.
    sections: dict[str, list[str]] = {}
    active_fn: str | None = None
    for line in text.splitlines():
        m = _SASS_FUNC_RE.match(line)
        if m:
            active_fn = m.group(1)
            sections.setdefault(active_fn, [])
            continue
        if active_fn is None:
            continue
        if ";" not in line:
            continue
        stmt = line.split(";", 1)[0]
        op_m = _SASS_OP_RE.match(stmt)
        if op_m:
            tok = op_m.group(1)
            if tok.upper() == tok and any(c.isalpha() for c in tok):
                sections[active_fn].append(tok)

    if not sections and resources:
        sections = {k: [] for k in resources}
    if not sections:
        sections = {default_symbol: []}

    out: list[dict[str, Any]] = []
    for sym, ops in sorted(sections.items()):
        res = resources.get(sym, {})
        stats = _classify_ops(ops)
        out.append(
            {
                "symbol": sym,
                "registers": res.get("registers"),
                "stack_frame_bytes": res.get("stack_frame_bytes", 0),
                "shared_memory_bytes": res.get("shared_memory_bytes", 0),
                **stats,
            }
        )
    return out


def parse_ptx_text(text: str, *, default_symbol: str = "kernel") -> dict[str, Any]:
    """Parse instruction statistics from PTX assembly text."""
    cleaned = _COMMENT_RE.sub("", text)
    entry_m = re.search(r"\.entry\s+([\w.$]+)", cleaned)
    sym = entry_m.group(1) if entry_m else default_symbol
    ops: list[str] = []
    for stmt in cleaned.split(";"):
        line = stmt.strip()
        if not line or line.startswith("."):
            continue
        m = _PTX_OP_RE.match(line)
        if m:
            ops.append(m.group(1))
    stats = _classify_ops(ops)
    return {
        "symbol": sym,
        "registers": None,
        "stack_frame_bytes": 0,
        "shared_memory_bytes": 0,
        **stats,
    }


_HTC_LDG_RE = re.compile(r"@llvm\.htc\.ldg(?:\.[a-z0-9_]+)*\.([a-z0-9]+)\b", re.IGNORECASE)
_AMDGCN_BUFFER_LOAD_RE = re.compile(
    r"@llvm\.amdgcn\.(?:raw|struct)\.buffer\.load(?:\.[a-z0-9_]+)*\.([a-z0-9]+)\b",
    re.IGNORECASE,
)
_LLVM_LOAD_RE = re.compile(
    r"\bload\s+(?:volatile\s+)?(?:<(\d+)\s*x\s*([a-z0-9]+)>|([a-z0-9]+))\s*,\s*ptr\s+addrspace\((\d+)\)",
    re.IGNORECASE,
)
_GFX_RE = re.compile(r"\bgfx([0-9a-z]+)\b", re.IGNORECASE)


def _llvm_type_bits(type_tok: str) -> int:
    tok = type_tok.lower()
    vec_m = re.match(r"^v(\d+)([a-z]+)(\d+)$", tok)
    if vec_m:
        return int(vec_m.group(1)) * int(vec_m.group(3))
    if tok in ("half", "bfloat", "bf16", "f16", "i16"):
        return 16
    if tok in ("float", "f32", "i32"):
        return 32
    if tok in ("double", "f64", "i64", "ptr"):
        return 64
    if tok in ("i8", "i1"):
        return 8
    m = re.search(r"(\d+)$", tok)
    return int(m.group(1)) if m else 32


def parse_llir_text(text: str, *, default_symbol: str = "kernel") -> dict[str, Any]:
    """Parse vector load widths, barriers, and spill ops from LLVM GPU IR (HPCC/ROCm/LLVM)."""
    sym_m = re.search(r"define\s+(?:dso_local\s+)?(?:amdgpu_kernel|ptx_kernel|dllexport\s+)?void\s+@([\w.$]+)\(", text)
    sym = sym_m.group(1) if sym_m else default_symbol

    ld_128 = 0
    ld_64 = 0
    ld_32 = 0
    local_loads = 0
    local_stores = 0
    bar_sync = 0
    instruction_count = 0

    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith(";"):
            continue
        if "=" in s or s.startswith(("call ", "store ", "br ", "ret ", "atomicrmw ")):
            instruction_count += 1
        htc_m = _HTC_LDG_RE.search(s) or _AMDGCN_BUFFER_LOAD_RE.search(s)
        if htc_m:
            bits = _llvm_type_bits(htc_m.group(1))
            if bits >= 128:
                ld_128 += 1
            elif bits >= 64:
                ld_64 += 1
            else:
                ld_32 += 1
            continue
        ld_m = _LLVM_LOAD_RE.search(s)
        if ld_m:
            vec_n, vec_t, scalar_t, addrspace = ld_m.groups()
            as_id = int(addrspace)
            if as_id == 5:
                local_loads += 1
            elif as_id in (0, 1):
                bits = int(vec_n) * _llvm_type_bits(vec_t) if vec_n else _llvm_type_bits(scalar_t)
                if bits >= 128:
                    ld_128 += 1
                elif bits >= 64:
                    ld_64 += 1
                else:
                    ld_32 += 1
        elif "store " in s and "addrspace(5)" in s:
            local_stores += 1
        if any(b in s for b in ("@llvm.htc.barrier", "@llvm.amdgcn.s.barrier", "@llvm.nvvm.barrier0")):
            bar_sync += 1

    return {
        "symbol": sym,
        "registers": None,
        "stack_frame_bytes": 0,
        "shared_memory_bytes": 0,
        "instruction_count": instruction_count,
        "ld_global_128": ld_128,
        "ld_global_64": ld_64,
        "ld_global_32_or_less": ld_32,
        "local_loads": local_loads,
        "local_stores": local_stores,
        "tma_bulk_loads": 0,
        "bar_sync_count": bar_sync,
        "mbarrier_count": 0,
        "pdl_wait_count": 0,
        "pdl_launch_dependents_count": 0,
        "pdl_release_position": "none",
    }


def parse_amdgcn_text(text: str, *, default_symbol: str = "kernel") -> dict[str, Any]:
    """Parse vector loads, barriers, registers, and spills from AMDGCN/HCU assembly."""
    sym_m = re.search(r"^\s*\.globl\s+([\w.$]+)", text, re.MULTILINE)
    sym = sym_m.group(1) if sym_m else default_symbol
    vgpr_m = re.search(r"\.vgpr_count:\s*(\d+)", text)
    smem_m = re.search(r"\.group_segment_fixed_size:\s*(\d+)", text)
    priv_m = re.search(r"\.private_segment_fixed_size:\s*(\d+)", text)

    ld_128 = 0
    ld_64 = 0
    ld_32 = 0
    local_loads = 0
    local_stores = 0
    bar_sync = 0
    instruction_count = 0

    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith((";", ".", "//")) or s.endswith(":"):
            continue
        instruction_count += 1
        low = s.lower()
        if low.startswith(("buffer_load_dwordx4", "global_load_dwordx4", "flat_load_dwordx4")):
            ld_128 += 1
        elif low.startswith(("buffer_load_dwordx2", "global_load_dwordx2", "flat_load_dwordx2")):
            ld_64 += 1
        elif low.startswith(("buffer_load_", "global_load_", "flat_load_")):
            ld_32 += 1
        elif low.startswith("scratch_load_"):
            local_loads += 1
        elif low.startswith("scratch_store_"):
            local_stores += 1
        if low.startswith("s_barrier"):
            bar_sync += 1

    return {
        "symbol": sym,
        "registers": int(vgpr_m.group(1)) if vgpr_m else None,
        "stack_frame_bytes": int(priv_m.group(1)) if priv_m else 0,
        "shared_memory_bytes": int(smem_m.group(1)) if smem_m else 0,
        "instruction_count": instruction_count,
        "ld_global_128": ld_128,
        "ld_global_64": ld_64,
        "ld_global_32_or_less": ld_32,
        "local_loads": local_loads,
        "local_stores": local_stores,
        "tma_bulk_loads": 0,
        "bar_sync_count": bar_sync,
        "mbarrier_count": 0,
        "pdl_wait_count": 0,
        "pdl_launch_dependents_count": 0,
        "pdl_release_position": "none",
    }


def _resolve_target_for_arch(arch_hint: str | None, fallback: TargetSpec) -> TargetSpec:
    if not arch_hint:
        return fallback
    gfx_m = _GFX_RE.search(arch_hint)
    if gfx_m:
        gfx = f"gfx{gfx_m.group(1).lower()}"
        if gfx in ("gfx928", "gfx936", "gfx938"):
            return get_target_spec(f"hcu-{gfx}")
        try:
            return get_target_spec(f"amd-{gfx}")
        except KeyError:
            return fallback
    m = _SM_RE.search(arch_hint)
    if not m:
        return fallback
    cc = int(m.group(1))
    if cc >= 120:
        return get_target_spec("nvidia-sm120")
    if cc >= 100:
        return get_target_spec("nvidia-sm100")
    if cc >= 90:
        return get_target_spec("nvidia-sm90")
    if cc >= 89:
        return get_target_spec("nvidia-sm89")
    if cc >= 86:
        return get_target_spec("nvidia-sm86")
    return get_target_spec("nvidia-sm80")


def evaluate_cubin_programs(
    programs: list[dict[str, Any]],
    *,
    target: TargetSpec,
    num_warps: int = 4,
    subject_meta: Mapping[str, Any] | None = None,
) -> AnalysisDocument:
    """Apply `nvidia-cubin-v1` rules to parsed SASS/PTX program records."""
    enriched: list[dict[str, Any]] = []
    findings: list[AnalysisFinding] = []

    for rec in programs:
        sym = str(rec.get("symbol", "kernel"))
        regs = rec.get("registers")
        smem = int(rec.get("shared_memory_bytes") or 0)
        warps = int(rec.get("num_warps") or num_warps)
        occ = target.topology.estimate_occupancy(
            registers_per_thread=regs,
            num_warps=warps,
            shared_memory_bytes=smem,
        )
        full = {
            **rec,
            "num_warps": warps,
            "waves_per_sm": occ["waves_per_sm"],
            "occupancy_ratio": occ["occupancy_ratio"],
            "occupancy_limiter": occ["limiter"],
        }
        enriched.append(full)
        loc = {"symbol": sym, "target": target.name}

        if (
            full.get("stack_frame_bytes", 0) > 0
            or full.get("local_loads", 0) > 0
            or full.get("local_stores", 0) > 0
        ):
            findings.append(
                AnalysisFinding(
                    rule="cubin/register-spill",
                    severity="warning",
                    location=loc,
                    evidence={
                        "registers": regs,
                        "stack_frame_bytes": full.get("stack_frame_bytes", 0),
                        "local_loads": full.get("local_loads", 0),
                        "local_stores": full.get("local_stores", 0),
                    },
                    remedy=CUBIN_PACK.rules[0].remedy,
                )
            )

        if (
            occ["waves_per_sm"] <= 1
            and occ["limiter"] == "registers"
            and (regs or 0) > 96
        ):
            findings.append(
                AnalysisFinding(
                    rule="cubin/low-occupancy",
                    severity="info",
                    location=loc,
                    evidence={
                        "registers": regs,
                        "num_warps": warps,
                        "waves_per_sm": occ["waves_per_sm"],
                        "occupancy_ratio": occ["occupancy_ratio"],
                        "limiter": occ["limiter"],
                    },
                    remedy=CUBIN_PACK.rules[1].remedy,
                )
            )

        narrow = full.get("ld_global_64", 0) + full.get("ld_global_32_or_less", 0)
        wide = full.get("ld_global_128", 0) + full.get("tma_bulk_loads", 0)
        if narrow >= 8 and wide == 0:
            findings.append(
                AnalysisFinding(
                    rule="cubin/narrow-global-loads",
                    severity="info",
                    location=loc,
                    evidence={
                        "ld_global_64": full.get("ld_global_64", 0),
                        "ld_global_32_or_less": full.get("ld_global_32_or_less", 0),
                        "ld_global_128": full.get("ld_global_128", 0),
                        "tma_bulk_loads": full.get("tma_bulk_loads", 0),
                    },
                    remedy=CUBIN_PACK.rules[2].remedy,
                )
            )

        if bool(full.get("pdl_wait_count", 0)) != bool(
            full.get("pdl_launch_dependents_count", 0)
        ):
            findings.append(
                AnalysisFinding(
                    rule="cubin/asymmetric-pdl",
                    severity="info",
                    location=loc,
                    evidence={
                        "pdl_wait_count": full.get("pdl_wait_count", 0),
                        "pdl_launch_dependents_count": full.get(
                            "pdl_launch_dependents_count", 0
                        ),
                        "pdl_release_position": full.get("pdl_release_position", "none"),
                    },
                    remedy=CUBIN_PACK.rules[3].remedy,
                )
            )

    subject = {"kind": "cubin", "target": target.name, **(dict(subject_meta or {}))}
    return AnalysisDocument(
        subject=subject,
        packs=(CUBIN_PACK,),
        facts={"programs": enriched},
        findings=deduplicate_findings(findings),
    )


def analyze_cubin_file(
    cubin_path: str | Path,
    *,
    metadata: Mapping[str, Any] | None = None,
    target: TargetSpec | None = None,
) -> AnalysisDocument:
    """Disassemble a `.cubin` with ``cuobjdump`` and run `nvidia-cubin-v1`."""
    path = Path(cubin_path)
    meta = dict(metadata or {})
    meta_json = path.with_suffix(".json")
    if not meta and meta_json.is_file():
        try:
            meta = json.loads(meta_json.read_text(encoding="utf-8"))
        except Exception:
            meta = {}

    resolved_target = target or detect_active_target()
    arch_hint = str(meta.get("target", ""))
    resolved_target = _resolve_target_for_arch(arch_hint, resolved_target)
    num_warps = int(meta.get("num_warps", 4))

    cuobjdump = find_cuobjdump()
    programs: list[dict[str, Any]] = []
    if cuobjdump is not None and path.is_file():
        proc = subprocess.run(
            [cuobjdump, "--dump-resource-usage", "--dump-sass", str(path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            programs = parse_sass_text(proc.stdout, default_symbol=path.stem)

    if not programs:
        ptx_path = path.with_suffix(".ptx")
        if ptx_path.is_file():
            programs = [parse_ptx_text(ptx_path.read_text(encoding="utf-8"), default_symbol=path.stem)]
        else:
            programs = [
                {
                    "symbol": str(meta.get("name", path.stem)),
                    "registers": meta.get("n_regs") or meta.get("num_regs"),
                    "stack_frame_bytes": int(meta.get("ptxas_stack_frame_bytes", 0) or 0),
                    "shared_memory_bytes": int(meta.get("shared", 0) or 0),
                    "local_loads": 1 if meta.get("ptxas_spill_load_bytes") else 0,
                    "local_stores": 1 if meta.get("ptxas_spill_store_bytes") else 0,
                    "ld_global_128": 0,
                    "ld_global_64": 0,
                    "ld_global_32_or_less": 0,
                    "tma_bulk_loads": 0,
                    "bar_sync_count": 0,
                    "mbarrier_count": 0,
                    "pdl_wait_count": 0,
                    "pdl_launch_dependents_count": 0,
                    "pdl_release_position": "none",
                    "instruction_count": 0,
                }
            ]

    for rec in programs:
        if rec.get("shared_memory_bytes") in (None, 0) and meta.get("shared"):
            rec["shared_memory_bytes"] = int(meta["shared"])
        if rec.get("registers") is None and (meta.get("n_regs") or meta.get("num_regs")):
            rec["registers"] = int(meta.get("n_regs") or meta.get("num_regs"))
        rec["num_warps"] = num_warps

    return evaluate_cubin_programs(
        programs,
        target=resolved_target,
        num_warps=num_warps,
        subject_meta={"path": str(path), "cuobjdump": cuobjdump or ""},
    )


__all__ = [
    "CUBIN_PACK",
    "analyze_cubin_file",
    "evaluate_cubin_programs",
    "find_cuobjdump",
    "parse_llir_text",
    "parse_ptx_text",
    "parse_sass_text",
]
