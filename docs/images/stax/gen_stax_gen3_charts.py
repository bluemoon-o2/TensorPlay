#!/usr/bin/env python3
"""Generate publication-grade light & dark SVG figures for Stax Gen-3 docs and README."""

from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

OUT_DIR = Path(__file__).resolve().parent

FONT_SANS = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
FONT_MONO = "'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"

THEMES = {
    "light": {
        "bg": "#FFFFFF",
        "card": "#F8FAFC",
        "card_alt": "#F1F5F9",
        "border": "#E2E8F0",
        "border_strong": "#CBD5E1",
        "grid": "#E2E8F0",
        "ink": "#0F172A",
        "ink_2": "#334155",
        "muted": "#64748B",
        "tp_cyan": "#0EA5E9",
        "tp_cyan_end": "#06B6D4",
        "tp_navy": "#23347A",
        "tp_navy_end": "#3B52A5",
        "accent_green": "#059669",
        "accent_green_bg": "#ECFDF5",
        "accent_green_bd": "#A7F3D0",
        "kicker_bg": "#EFF6FF",
        "kicker_ink": "#1D4ED8",
        "kicker_bd": "#BFDBFE",
        "tier1_bg": "#EFF6FF",
        "tier1_bd": "#93C5FD",
        "tier2_bg": "#ECFEFF",
        "tier2_bd": "#67E8F9",
        "tier3_bg": "#F0FDF4",
        "tier3_bd": "#86EFAC",
        "tier4_bg": "#F8FAFC",
        "tier4_bd": "#94A3B8",
        "pill_bg": "#FFFFFF",
    },
    "dark": {
        "bg": "#0D1117",
        "card": "#161B22",
        "card_alt": "#1C2330",
        "border": "#262E3A",
        "border_strong": "#374151",
        "grid": "#21262D",
        "ink": "#F0F6FC",
        "ink_2": "#C9D1D9",
        "muted": "#8B949E",
        "tp_cyan": "#22D3EE",
        "tp_cyan_end": "#06B6D4",
        "tp_navy": "#60A5FA",
        "tp_navy_end": "#3B82F6",
        "accent_green": "#34D399",
        "accent_green_bg": "#064E3B",
        "accent_green_bd": "#065F46",
        "kicker_bg": "#172554",
        "kicker_ink": "#93C5FD",
        "kicker_bd": "#1E3A8A",
        "tier1_bg": "#111B2E",
        "tier1_bd": "#2563EB",
        "tier2_bg": "#0D222B",
        "tier2_bd": "#0891B2",
        "tier3_bg": "#0D261F",
        "tier3_bd": "#059669",
        "tier4_bg": "#161B22",
        "tier4_bd": "#4B5563",
        "pill_bg": "#0D1117",
    },
}


def txt(
    x: float,
    y: float,
    s: str,
    *,
    size: float = 12,
    weight: str = "400",
    fill: str = "#0F172A",
    anchor: str = "start",
    mono: bool = False,
) -> str:
    ff = FONT_MONO if mono else FONT_SANS
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{ff}" font-size="{size}" '
        f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{escape(s)}</text>'
    )


def pill(
    x: float,
    y: float,
    w: float,
    h: float,
    label: str,
    *,
    bg: str,
    bd: str,
    ink: str,
    size: float = 10.5,
) -> str:
    return "\n".join([
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{h/2:.1f}" fill="{bg}" stroke="{bd}" stroke-width="1"/>',
        txt(x + w / 2, y + h / 2 + size * 0.35, label, size=size, weight="700", fill=ink, anchor="middle", mono=True),
    ])


def render_architecture(theme_name: str) -> str:
    t = THEMES[theme_name]
    W, H = 1180, 504
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        f'<rect x="0.5" y="0.5" width="{W-1}" height="{H-1}" rx="14" fill="{t["bg"]}" stroke="{t["border"]}" stroke-width="1"/>',
        pill(28, 20, 340, 22, "STAX GEN-3 · 32 TARGETS · ZERO FORK", bg=t["kicker_bg"], bd=t["kicker_bd"], ink=t["kicker_ink"]),
        txt(28, 64, "TensorPlay Stax Gen-3: Whole-Program Compiler from Cloud GPUs to Zero-Python Edge", size=20.5, weight="700", fill=t["ink"]),
    ]

    tiers = [
        (
            "FRONTEND & ELEVATION",
            t["tier1_bg"],
            t["tier1_bd"],
            [
                ("tp.compile + FrameEval", "PEP 523 zero-frame dispatch · 34 ns guards", "Auto-elevates Dense, MoE & 14-op GQA"),
                ("White-Box Checkpoints", "StageCheckpoint: stop / diff / override", "Resume compilation from any stage JSON"),
                ("tp-opt Autonomous Loop", "FileGpuLease + GitWorktreeSandbox", "Multi-run noise, redline & 8-target gates"),
            ],
        ),
        (
            "WHOLE-PROGRAM IR",
            t["tier2_bg"],
            t["tier2_bd"],
            [
                ("ProgramGraph & DAG", "Dinic antichain residency · PDL streams", "Post-compile n_regs deadlock prevention"),
                ("SharedScratchArena", "Cross-bucket affine memory planner", "Zero-fragmentation 18.67 MB/bucket pool"),
                ("3-Tier Static Analyzer", "Schedule · TTGIR · SASS + HPCC LLIR", "Register spill, occupancy & LDG.128 audit"),
                ("MeshPlacement + SBP", "DeviceMesh <-> DTensor SBP bridge", "Multi-chip 4D topology & comm cost model"),
            ],
        ),
        (
            "MULTI-DSL KERNELS",
            t["tier3_bg"],
            t["tier3_bd"],
            [
                ("Persistent Megakernels", "14-op GQA · Paged-KV W4A16 · 4L Chain", "Sparse MoE BF16/W4A16 · 64-lane 128b"),
                ("TileLang & CuTeDSL", "Live TileLang (CUDA + MetaX HPCC)", "CuTeDSL zero-copy DLPack · SM90+ TMA"),
                ("Structured TLE Emitters", "local_ptr · async pipe · remote comm", "Fork-free provider capability negotiation"),
                ("Edge C++20 & .play v2", "AVX2 · ARM64 NEON · RISC-V RVV Q4_0", "Zero-Python C11 mmap PlayRuntime"),
            ],
        ),
        (
            "32 HARDWARE TARGETS",
            t["tier4_bg"],
            t["tier4_bd"],
            [
                ("NVIDIA & AMD GPUs", "SM80–SM120 · TileIR · CDNA3 / RDNA3", "32-lane & 64-lane warp auto-geometry"),
                ("Domestic GPUs & NPUs", "MetaX C550/C500 · Ascend · MLU · MUSA", "Enflame GCU · Iluvatar CoreX · Hygon"),
                ("Edge CPU / DSP / RISC-V", "x86_64 AVX2 · ARM64 NEON · RVV 1.0", "Qualcomm Hexagon · SpacemiT K3 · MCU"),
            ],
        ),
    ]

    y = 82.0
    for label, bg, bd, cards in tiers:
        parts.append(f'<rect x="28" y="{y:.1f}" width="1124" height="88" rx="10" fill="{bg}" stroke="{bd}" stroke-width="1.2"/>')
        parts.append(txt(42, y + 48, label, size=10.5, weight="700", fill=t["ink_2"], mono=True))
        n = len(cards)
        x0 = 200.0
        gap = 10.0
        cw = (1138.0 - x0 - gap * (n - 1)) / n
        for i, (title, l1, l2) in enumerate(cards):
            cx = x0 + i * (cw + gap)
            parts.append(f'<rect x="{cx:.1f}" y="{y+9:.1f}" width="{cw:.1f}" height="70" rx="7" fill="{t["pill_bg"]}" stroke="{t["border"]}" stroke-width="1"/>')
            parts.append(txt(cx + 12, y + 29, title, size=12, weight="700", fill=t["ink"]))
            parts.append(txt(cx + 12, y + 48, l1, size=9.8, weight="400", fill=t["ink_2"]))
            parts.append(txt(cx + 12, y + 64, l2, size=9.4, weight="400", fill=t["muted"]))
        y += 100.0

    parts.append(
        txt(
            28,
            H - 12,
            "Verified on real silicon: NVIDIA RTX 3090 (SM86) · MetaX C550 (Mars X203, HPCC 3.8.2.5) · ARM64 NEON (aarch64) · x86_64 AVX2",
            size=9.5,
            fill=t["muted"],
            mono=True,
        )
    )
    parts.append("</svg>")
    return "\n".join(parts)


def render_benchmarks(theme_name: str) -> str:
    t = THEMES[theme_name]
    W, H = 1180, 500
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        "<defs>",
        f'  <linearGradient id="staxCyan_{theme_name}" x1="0" y1="0" x2="1" y2="0">',
        f'    <stop offset="0%" stop-color="{t["tp_cyan"]}"/>',
        f'    <stop offset="100%" stop-color="{t["tp_cyan_end"]}"/>',
        "  </linearGradient>",
        f'  <linearGradient id="staxNavy_{theme_name}" x1="0" y1="0" x2="1" y2="0">',
        f'    <stop offset="0%" stop-color="{t["tp_navy"]}"/>',
        f'    <stop offset="100%" stop-color="{t["tp_navy_end"]}"/>',
        "  </linearGradient>",
        "</defs>",
        f'<rect x="0.5" y="0.5" width="{W-1}" height="{H-1}" rx="14" fill="{t["bg"]}" stroke="{t["border"]}" stroke-width="1"/>',
        pill(28, 20, 395, 22, "REAL SILICON · RTX 3090 + METAX C550 + ARM64 NEON", bg=t["kicker_bg"], bd=t["kicker_bd"], ink=t["kicker_ink"]),
        txt(28, 64, "Stax Gen-3 Persistent Megakernels & Cloud-to-Edge Measured Speedups", size=20.5, weight="700", fill=t["ink"]),
    ]

    # Left panel: horizontal speedup bars
    lx, ly, lw, lh = 28, 84, 720, 384
    parts.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="10" fill="{t["card"]}" stroke="{t["border"]}" stroke-width="1"/>')
    parts.append(txt(lx + 18, ly + 28, "Single-Launch Persistent Megakernel Speedup vs Eager (Real Weights & Shapes)", size=13, weight="700", fill=t["ink"]))
    parts.append(txt(lx + 18, ly + 46, "0 spills across all single-layer kernels · post-compile n_regs residency admission", size=10.5, fill=t["muted"]))

    bars = [
        ("C550 · MiniCPM5-15B MoE W4A16 (160E/Top16)", 24.63, "178.4 us · 1 launch", f"url(#staxCyan_{theme_name})"),
        ("C550 · MiniCPM5-15B MoE BF16 (160E/Top16)", 23.27, "188.8 us · 570 GB/s", f"url(#staxCyan_{theme_name})"),
        ("C550 · Qwen3-0.6B 28L Real Weights BF16", 10.84, "211.8 tok/s · 28 vs 392", f"url(#staxNavy_{theme_name})"),
        ("C550 · Qwen3-0.6B 28L Real Paged-W4A16", 10.01, "195.5 tok/s · 0 spills", f"url(#staxNavy_{theme_name})"),
        ("RTX 3090 · Qwen3-0.6B 28L Paged-W4A16", 9.56, "761.6 tok/s · 1.31 ms", f"url(#staxNavy_{theme_name})"),
        ("C550 · Qwen3-0.6B L0 Batched B=8 TC MLP", 5.29, "78.2 us · 241 GB/s", f"url(#staxCyan_{theme_name})"),
    ]
    max_val = 27.5
    bar_x = lx + 18
    bar_max_w = lw - 36
    row_y = ly + 70
    for title, val, detail, grad in bars:
        parts.append(txt(bar_x, row_y + 12, title, size=11, weight="600", fill=t["ink"]))
        parts.append(txt(bar_x + bar_max_w, row_y + 12, f"{val:.2f}x  ({detail})", size=10.5, weight="700", fill=t["accent_green"], anchor="end", mono=True))
        track_y = row_y + 20
        parts.append(f'<rect x="{bar_x}" y="{track_y}" width="{bar_max_w}" height="16" rx="4" fill="{t["card_alt"]}" stroke="{t["border"]}" stroke-width="0.8"/>')
        bw = max(14.0, (val / max_val) * bar_max_w)
        parts.append(f'<rect x="{bar_x}" y="{track_y}" width="{bw:.1f}" height="16" rx="4" fill="{grad}"/>')
        row_y += 51

    # Right panel: 3 highlight cards
    rx, ry, rw = 766, 84, 386
    cards = [
        (
            "ZERO-PYTHON C11 .play v2 (ARM64 NEON)",
            "0.00e+00",
            "Bit-exact Q4_0 · Qwen3-0.6B L0",
            [
                "Weights: 36.00 MB FP32 -> 5.62 MB Q4_0 (6.40x)",
                "Latency: 0.672 ms -> 0.367 ms (1.83x faster)",
                "Runtime: gcc -std=c11, zero_copy_mmap=1",
            ],
        ),
        (
            "64-LANE SILICON CO-DESIGN (METAX C550)",
            "23 / 23",
            "Full Stax Gen-3 suite on Mars X203",
            [
                "num_warps=2 (2x64=128 thr): 100% 128b v8i16",
                "Post-compile n_regs admission: 0 deadlocks",
                "HPCC hcfatbin+llir analyzer & TileLang live",
            ],
        ),
        (
            "CROSS-BUCKET MEMORY & MULTI-DSL",
            "18.67 MB",
            "SharedScratchArena pool / bucket",
            [
                "Prefill SwiGLU GEMM: 1.05x-1.27x on RTX 3090",
                "Live TileLang (CUDA + HPCC) & CuTeDSL 4.8",
                "White-box StageCheckpoint + tp-opt 8/8 gate",
            ],
        ),
    ]
    cy = ry
    for klabel, big, sub, bullets in cards:
        ch = 120
        parts.append(f'<rect x="{rx}" y="{cy}" width="{rw}" height="{ch}" rx="10" fill="{t["card"]}" stroke="{t["border"]}" stroke-width="1"/>')
        parts.append(txt(rx + 16, cy + 20, klabel, size=9.8, weight="700", fill=t["kicker_ink"], mono=True))
        parts.append(txt(rx + 16, cy + 48, big, size=23, weight="700", fill=t["ink"], mono=True))
        parts.append(txt(rx + 150, cy + 44, sub, size=10.2, weight="600", fill=t["ink_2"]))
        by = cy + 68
        for b in bullets:
            parts.append(txt(rx + 16, by, f"• {b}", size=9.8, fill=t["muted"]))
            by += 16
        cy += ch + 12

    parts.append(
        txt(
            28,
            H - 12,
            "All runs numerically verified against eager BF16/FP32 references (rel_err <= 3.6e-3 GPU, bit-exact 0.00e+00 C11 edge).",
            size=9.5,
            fill=t["muted"],
            mono=True,
        )
    )
    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for theme in ("light", "dark"):
        (OUT_DIR / f"stax-gen3-architecture-{theme}.svg").write_text(
            render_architecture(theme), encoding="utf-8"
        )
        (OUT_DIR / f"stax-gen3-benchmarks-{theme}.svg").write_text(
            render_benchmarks(theme), encoding="utf-8"
        )
    print(f"Generated 4 SVG figures in {OUT_DIR}")


if __name__ == "__main__":
    main()
