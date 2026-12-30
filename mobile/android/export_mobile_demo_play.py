#!/usr/bin/env python3
"""Export a self-verifying multi-arch Q4_0 mobile demo `.play v2` fat archive.

Produces:
  1. `<out>.play`: Page-aligned, zero-pickle, CRC32/SHA-256 verified `.play v2`
     archive containing one 4KB-aligned Q4_0 SwiGLU MLP weight arena
     (`H=512, I=1408`, ~1.15 MB vs ~8.65 MB FP32) and multi-platform targets:
       - `cpu:linux-x86_64` (native host `.so`)
       - `cpu:android-arm64` (Android NDK arm64-v8a `.so` + W^X-safe builtin)
       - `cpu:android-x86_64` (Android emulator x86_64 W^X-safe builtin)
  2. `<out>.golden.json`: Deterministic input vector & exact dequantized FP32
     reference output for live on-device accuracy verification inside Android.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tensorplay.compiler.backends.stax.codegen.edge_cpp import (  # noqa: E402
    EdgeCppQ4Runner,
    compile_edge_cpp_swiglu_q4_0,
    dequantize_q4_0_numpy,
    detect_android_ndk,
    quantize_pack_q4_0_numpy,
)
from tensorplay.export.play import save_multi_bucket_play, verify_play_archive  # noqa: E402


def export_mobile_demo(
    out_play: Path,
    golden_json: Path | None = None,
    *,
    hidden_size: int = 512,
    intermediate_size: int = 1408,
    seed: int = 2026,
) -> dict:
    rng = np.random.default_rng(seed)
    rms_w = (rng.standard_normal(hidden_size) * 0.2 + 1.0).astype(np.float32)
    w_gu_f32 = (rng.standard_normal((2 * intermediate_size, hidden_size)) * 0.06).astype(np.float32)
    w_dn_f32 = (rng.standard_normal((hidden_size, intermediate_size)) * 0.06).astype(np.float32)

    w_gu_q, w_gu_s = quantize_pack_q4_0_numpy(w_gu_f32)
    w_dn_q, w_dn_s = quantize_pack_q4_0_numpy(w_dn_f32)

    # Exact dequantized reference check
    x_in = rng.standard_normal(hidden_size).astype(np.float32)
    inv_rms = 1.0 / np.sqrt(np.mean(x_in * x_in) + 1e-6)
    xn = x_in * inv_rms * rms_w
    w_gu_ref = dequantize_q4_0_numpy(w_gu_q, w_gu_s)
    w_dn_ref = dequantize_q4_0_numpy(w_dn_q, w_dn_s)
    g = w_gu_ref[:intermediate_size] @ xn
    u = w_gu_ref[intermediate_size:] @ xn
    silu_g = g / (1.0 + np.exp(-g))
    expected_out = (x_in + w_dn_ref @ (silu_g * u)).astype(np.float32)

    builtin_name = f"swiglu_q4_0_{hidden_size}_{intermediate_size}"
    with tempfile.TemporaryDirectory(prefix="tp_mobile_demo_") as tmp:
        tmp_dir = Path(tmp)
        host_art = compile_edge_cpp_swiglu_q4_0(
            hidden_size,
            intermediate_size,
            output_dir=tmp_dir,
            openmp=False,
            target="host",
        )
        host_runner = EdgeCppQ4Runner(host_art)
        host_out = host_runner(x_in, rms_w, w_gu_q, w_gu_s, w_dn_q, w_dn_s)
        max_err = float(np.max(np.abs(host_out - expected_out)))
        if max_err > 1e-4:
            raise RuntimeError(f"Host Q4_0 verification failed: max_err={max_err}")

        target_artifacts: dict[str, dict] = {
            "cpu:linux-x86_64": {
                "abi": "linux-x86_64",
                "device_type": "cpu",
                "arch": "x86_64",
                "priority": 80,
                "isa": host_art.isa_tag,
                "binary_bytes": host_art.library_path.read_bytes(),
                "builtin_kernel": builtin_name,
            },
            "cpu:android-x86_64": {
                "abi": "android-x86_64",
                "device_type": "cpu",
                "arch": "x86_64",
                "priority": 85,
                "isa": "x86_64-android",
                "builtin_kernel": builtin_name,
            },
        }

        if detect_android_ndk() is not None:
            arm_art = compile_edge_cpp_swiglu_q4_0(
                hidden_size,
                intermediate_size,
                output_dir=tmp_dir,
                openmp=False,
                target="android-arm64",
            )
            target_artifacts["cpu:android-arm64"] = {
                "abi": "android-arm64",
                "device_type": "cpu",
                "arch": "aarch64",
                "priority": 90,
                "isa": arm_art.isa_tag,
                "binary_bytes": arm_art.library_path.read_bytes(),
                "builtin_kernel": builtin_name,
            }
        else:
            target_artifacts["cpu:android-arm64"] = {
                "abi": "android-arm64",
                "device_type": "cpu",
                "arch": "aarch64",
                "priority": 90,
                "isa": "aarch64-neon-dotprod",
                "builtin_kernel": builtin_name,
            }

        weights = {
            "rms_w": rms_w.tobytes(),
            "w_gu_q": w_gu_q.tobytes(),
            "w_gu_s": w_gu_s.tobytes(),
            "w_dn_q": w_dn_q.tobytes(),
            "w_dn_s": w_dn_s.tobytes(),
        }
        # MACs = 3 * H * I; FLOPs = 6 * H * I
        flops = 6 * hidden_size * intermediate_size
        meta = save_multi_bucket_play(
            out_play,
            model_name="mega_mobile_q4_swiglu",
            weights=weights,
            buckets={
                "decode_1": {
                    "hidden_size": hidden_size,
                    "intermediate_size": intermediate_size,
                    "quantization": "q4_0",
                    "flops": flops,
                }
            },
            shared_pool_bytes=(hidden_size + intermediate_size) * 4,
            numerical_contract={
                "reference_max_abs_err": max_err,
                "tolerance": 1e-4,
            },
            target_artifacts=target_artifacts,
            native_constant_order=("rms_w", "w_gu_q", "w_gu_s", "w_dn_q", "w_dn_s"),
            native_input_shapes=((hidden_size,),),
            native_output_shapes=((hidden_size,),),
        )

    verify = verify_play_archive(out_play)
    if not verify["ok"]:
        raise RuntimeError(f"Generated .play archive failed verification: {verify['errors']}")

    if golden_json is not None:
        golden_json.parent.mkdir(parents=True, exist_ok=True)
        golden_payload = {
            "model_name": "mega_mobile_q4_swiglu",
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "quantization": "Q4_0",
            "flops_per_step": flops,
            "archive_size_bytes": out_play.stat().st_size,
            "abi_contract_sha256": meta["abi_contract_sha256"],
            "tolerance": 1e-4,
            "input": [round(float(v), 7) for v in x_in],
            "expected_output": [round(float(v), 7) for v in expected_out],
        }
        golden_json.write_text(json.dumps(golden_payload), encoding="utf-8")

    return {"meta": meta, "verify": verify, "host_max_err": max_err}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Output .play file path.")
    parser.add_argument("--golden", type=Path, default=None, help="Output golden JSON path.")
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--intermediate", type=int, default=1408)
    args = parser.parse_args()

    res = export_mobile_demo(
        args.out,
        args.golden,
        hidden_size=args.hidden,
        intermediate_size=args.intermediate,
    )
    print(
        f"Exported {args.out} ({args.out.stat().st_size / 1024:.1f} KB) | "
        f"verify=OK | blobs={res['verify']['blob_count']} | "
        f"host_max_err={res['host_max_err']:.2e}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
