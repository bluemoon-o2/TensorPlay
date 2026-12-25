#!/usr/bin/env python3
"""Emit one translation unit per fused-attention backward leaf.

Follows the same layout as generate_flash_leaves.py: splitting the backward schedule by head dim,
element type, causal flag, and dropout flag lets nvcc compile all 44 leaves in
parallel instead of serializing every backward kernel instantiation inside
AttentionKernels.cu.
"""
from __future__ import annotations

import pathlib

OUT = pathlib.Path(__file__).resolve().parents[1] / "src/backend/cuda/transformers"

DTYPES = {"fp16": "cutlass::half_t", "bf16": "cutlass::bfloat16_t"}
HEAD_DIMS = (32, 64, 96, 128, 192, 256)

TEMPLATE = """// One leaf of the fused attention backward schedule, in a file of its own.
//
// Splitting the schedule this way keeps per-TU memory bounded and lets nvcc
// compile every backward variant in parallel.
#include "FlashBwdLauncher.h"

namespace tensorplay_native_flash {{

template void launch_tp_flash_bwd<{ctype}, {width}, {dropout_flag}, {causal_flag}>(
    Flash_bwd_params& params,
    int64_t B, int64_t H, int64_t lq, int64_t lk,
    bool has_alibi, bool varlen, cudaStream_t stream);

}}  // namespace tensorplay_native_flash
"""


def emit() -> list[pathlib.Path]:
    written: list[pathlib.Path] = []
    for width in HEAD_DIMS:
        for tag, ctype in DTYPES.items():
            for causal in (False, True):
                for dropout in (False, True):
                    if width == 256 and dropout:
                        continue
                    causal_suffix = "_causal" if causal else ""
                    dropout_suffix = "_dropout" if dropout else ""
                    name = f"flash_bwd_hdim{width}_{tag}{causal_suffix}{dropout_suffix}_sm80.cu"
                    path = OUT / name
                    content = TEMPLATE.format(
                        ctype=ctype,
                        width=width,
                        dropout_flag="true" if dropout else "false",
                        causal_flag="true" if causal else "false",
                    )
                    if not path.exists() or path.read_text() != content:
                        path.write_text(content)
                    written.append(path)
    return written


if __name__ == "__main__":
    paths = emit()
    for p in sorted(paths, key=lambda x: x.name):
        print(f"src/backend/cuda/transformers/{p.name}")
    print(f"# Total: {len(paths)} files")
