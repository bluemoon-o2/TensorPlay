#!/usr/bin/env python3
"""Generate publication-grade light & dark SVG figures for docs/metax.md and README."""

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
        "baseline": "#94A3B8",
        "baseline_soft": "#CBD5E1",
        "accent_green": "#059669",
        "accent_green_bg": "#ECFDF5",
        "accent_green_bd": "#A7F3D0",
        "kicker_bg": "#EFF6FF",
        "kicker_ink": "#1D4ED8",
        "kicker_bd": "#BFDBFE",
        "ceiling": "#DC2626",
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
        "baseline": "#4B5563",
        "baseline_soft": "#374151",
        "accent_green": "#34D399",
        "accent_green_bg": "#064E3B",
        "accent_green_bd": "#065F46",
        "kicker_bg": "#172554",
        "kicker_ink": "#93C5FD",
        "kicker_bd": "#1E3A8A",
        "ceiling": "#F87171",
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
    letter_spacing: float = 0.0,
) -> str:
    ff = FONT_MONO if mono else FONT_SANS
    ls = f' letter-spacing="{letter_spacing}"' if letter_spacing else ""
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{ff}" font-size="{size}" '
        f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}"{ls}>{escape(s)}</text>'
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
    size: float = 11,
    mono: bool = True,
) -> str:
    return "\n".join([
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{h/2:.1f}" fill="{bg}" stroke="{bd}" stroke-width="1"/>',
        txt(x + w / 2, y + h / 2 + size * 0.35, label, size=size, weight="700", fill=ink, anchor="middle", mono=mono),
    ])


def render_06b_figure(theme_name: str) -> str:
    t = THEMES[theme_name]
    W, H = 1180, 560
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        "<defs>",
        f'  <linearGradient id="gradCyan_{theme_name}" x1="0" y1="0" x2="1" y2="0">',
        f'    <stop offset="0%" stop-color="{t["tp_cyan"]}"/>',
        f'    <stop offset="100%" stop-color="{t["tp_cyan_end"]}"/>',
        "  </linearGradient>",
        f'  <linearGradient id="gradNavy_{theme_name}" x1="0" y1="0" x2="1" y2="0">',
        f'    <stop offset="0%" stop-color="{t["tp_navy"]}"/>',
        f'    <stop offset="100%" stop-color="{t["tp_navy_end"]}"/>',
        "  </linearGradient>",
        "</defs>",
        f'<rect x="0.5" y="0.5" width="{W-1}" height="{H-1}" rx="14" fill="{t["bg"]}" stroke="{t["border"]}" stroke-width="1"/>',
    ]

    # Header band
    parts.append(pill(28, 22, 232, 22, "METAX C550 · HPCC 3.8.2.5 · BF16", bg=t["kicker_bg"], bd=t["kicker_bd"], ink=t["kicker_ink"], size=10.5))
    parts.append(txt(28, 68, "Qwen3-0.6B End-to-End Serving: MegaInfer vs vLLM-Mars", size=22, weight="700", fill=t["ink"]))
    parts.append(txt(28, 88, "1× MetaX C550 (64 GB HBM2e, aarch64) · Real checkpoint (hf-models/Qwen-Qwen3-0.6B) · Faster on 11/11 metrics", size=12.5, fill=t["muted"]))

    # Top KPI row (4 cards)
    kpis = [
        ("13.76×", "Faster Cold Start", "11.50 s vs 158.21 s"),
        ("+26.6%", "Prefill B=4×2048", "85,580 vs 67,622 tok/s"),
        ("15,869", "Peak Decode tok/s", "B=256 Pure (+64.8% vs vLLM)"),
        ("100%", "Greedy Determinism", "3/3 bit-exact · 9/9 Graph buckets"),
    ]
    kx0, kw, kgap = 28, 270, 14.6
    for i, (val, label, sub) in enumerate(kpis):
        kx = kx0 + i * (kw + kgap)
        parts.append(f'<rect x="{kx:.1f}" y="104" width="{kw:.1f}" height="68" rx="10" fill="{t["card"]}" stroke="{t["border"]}" stroke-width="1"/>')
        parts.append(f'<rect x="{kx:.1f}" y="104" width="4" height="68" rx="2" fill="{t["tp_cyan"] if i % 2 == 0 else t["accent_green"]}"/>')
        parts.append(txt(kx + 16, 132, val, size=21, weight="700", fill=t["ink"], mono=True))
        parts.append(txt(kx + 16, 149, label, size=11.5, weight="600", fill=t["ink_2"]))
        parts.append(txt(kx + 16, 164, sub, size=10.5, fill=t["muted"], mono=True))

    # Left Panel: Continuous-Batching Decode B=16..256
    lx, ly, lw, lh = 28, 188, 672, 344
    parts.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="12" fill="{t["card"]}" stroke="{t["border"]}" stroke-width="1"/>')
    parts.append(txt(lx + 18, ly + 26, "Continuous-Batching Decode Throughput (tok/s)", size=14.5, weight="700", fill=t["ink"]))
    parts.append(txt(lx + 18, ly + 43, "prompt = 256, output = 128 tokens · higher is better", size=11, fill=t["muted"]))

    # Legend top-right of left panel
    leg_y = ly + 24
    for ox, col, lab in [
        (lx + 365, t["tp_cyan"], "MegaInfer Pure"),
        (lx + 478, t["tp_navy"], "MegaInfer E2E"),
        (lx + 580, t["baseline"], "vLLM-Mars"),
    ]:
        parts.append(f'<rect x="{ox}" y="{leg_y - 8}" width="10" height="10" rx="2.5" fill="{col}"/>')
        parts.append(txt(ox + 14, leg_y + 1, lab, size=10.5, weight="600", fill=t["ink_2"]))

    # Bar geometry
    bar_x0 = lx + 68
    bar_max_w = 465.0
    max_val = 16500.0
    # Grid lines
    for tick in (0, 4000, 8000, 12000, 16000):
        gx = bar_x0 + (tick / max_val) * bar_max_w
        parts.append(f'<line x1="{gx:.1f}" y1="{ly + 56}" x2="{gx:.1f}" y2="{ly + 286}" stroke="{t["grid"]}" stroke-width="1" stroke-dasharray="3,3"/>')
        parts.append(txt(gx, ly + 300, f"{tick//1000}k" if tick else "0", size=10, fill=t["muted"], anchor="middle", mono=True))

    rows = [
        ("B=16", 4712.7, 4180.3, 2847.7, "+46.8% E2E"),
        ("B=32", 7053.1, 6090.7, 4475.1, "+36.1% E2E"),
        ("B=64", 7882.4, 6882.1, 6241.0, "+10.3% E2E"),
        ("B=128", 13099.3, 10283.1, 7968.2, "+29.1% E2E"),
        ("B=256", 15868.7, 11143.8, 9631.4, "+15.7% E2E"),
    ]
    row_h = 44
    for idx, (lbl, pure, e2e, vllm, badge) in enumerate(rows):
        ry = ly + 64 + idx * row_h
        parts.append(txt(bar_x0 - 10, ry + 22, lbl, size=12, weight="700", fill=t["ink"], anchor="end", mono=True))
        # Pure bar
        wp = (pure / max_val) * bar_max_w
        we = (e2e / max_val) * bar_max_w
        wv = (vllm / max_val) * bar_max_w
        parts.append(f'<rect x="{bar_x0:.1f}" y="{ry + 2}" width="{wp:.1f}" height="10" rx="3" fill="url(#gradCyan_{theme_name})"/>')
        parts.append(txt(bar_x0 + wp + 6, ry + 10.5, f"{pure:,.0f}", size=10, weight="700", fill=t["tp_cyan"], mono=True))
        parts.append(f'<rect x="{bar_x0:.1f}" y="{ry + 14}" width="{we:.1f}" height="10" rx="3" fill="url(#gradNavy_{theme_name})"/>')
        parts.append(txt(bar_x0 + we + 6, ry + 22.5, f"{e2e:,.0f}", size=10, weight="600", fill=t["tp_navy"], mono=True))
        parts.append(f'<rect x="{bar_x0:.1f}" y="{ry + 26}" width="{wv:.1f}" height="9" rx="3" fill="{t["baseline"]}"/>')
        parts.append(txt(bar_x0 + wv + 6, ry + 34, f"{vllm:,.0f}", size=9.5, fill=t["muted"], mono=True))
        # Delta pill at right edge
        parts.append(pill(lx + lw - 96, ry + 10, 82, 20, badge, bg=t["accent_green_bg"], bd=t["accent_green_bd"], ink=t["accent_green"], size=9.5))

    # Low-batch latency callout footer inside left panel
    parts.append(f'<rect x="{lx + 16}" y="{ly + 308}" width="{lw - 32}" height="26" rx="6" fill="{t["card_alt"]}" stroke="{t["border"]}" stroke-width="1"/>')
    parts.append(txt(lx + 26, ly + 325, "Low-latency interactive:   B=1: 435.2 Pure / 393.8 E2E vs 266.0 (+48.0% E2E · 2.30 ms TPOT)   ·   B=4: 1,490 / 1,356 vs 957 (+41.6%)", size=10.5, weight="600", fill=t["ink_2"], mono=False))

    # Right Panel Top: Cold Start
    rx, rw = 716, 436
    parts.append(f'<rect x="{rx}" y="{ly}" width="{rw}" height="148" rx="12" fill="{t["card"]}" stroke="{t["border"]}" stroke-width="1"/>')
    parts.append(txt(rx + 18, ly + 26, "Cold Start to First Request (seconds)", size=14.5, weight="700", fill=t["ink"]))
    parts.append(txt(rx + 18, ly + 43, "Model load + KV pool + CUDA Graph capture · lower is better", size=11, fill=t["muted"]))
    parts.append(pill(rx + rw - 114, ly + 15, 98, 22, "13.76× FASTER", bg=t["accent_green_bg"], bd=t["accent_green_bd"], ink=t["accent_green"], size=10))

    cs_x0, cs_max_w = rx + 96, 260.0
    for idx, (name, val, col, bold) in enumerate([
        ("MegaInfer", 11.50, f"url(#gradCyan_{theme_name})", True),
        ("vLLM-Mars", 158.21, t["baseline"], False),
    ]):
        cy = ly + 66 + idx * 34
        bw = max(14.0, (val / 165.0) * cs_max_w)
        parts.append(txt(cs_x0 - 10, cy + 15, name, size=11.5, weight="700" if bold else "500", fill=t["ink"] if bold else t["muted"], anchor="end"))
        parts.append(f'<rect x="{cs_x0}" y="{cy}" width="{bw:.1f}" height="22" rx="5" fill="{col}"/>')
        parts.append(txt(cs_x0 + bw + 8, cy + 15, f"{val:.2f} s", size=12, weight="700" if bold else "500", fill=t["ink"] if bold else t["muted"], mono=True))

    # Right Panel Bottom: Prefill
    py = ly + 162
    parts.append(f'<rect x="{rx}" y="{py}" width="{rw}" height="182" rx="12" fill="{t["card"]}" stroke="{t["border"]}" stroke-width="1"/>')
    parts.append(txt(rx + 18, py + 26, "Compute-Bound Prefill Throughput (tok/s)", size=14.5, weight="700", fill=t["ink"]))
    parts.append(txt(rx + 18, py + 43, "Native HPCC libhcFlashAttn paged varlen · zero-copy output", size=11, fill=t["muted"]))

    pf_x0, pf_max_w, pf_max = rx + 84, 248.0, 92000.0
    pf_rows = [
        ("B=4×2048", 85580, 67622, "+26.6%"),
        ("B=8×2048", 85003, 78406, "+8.4%"),
    ]
    for idx, (lbl, tp_v, vl_v, badge) in enumerate(pf_rows):
        ry = py + 62 + idx * 54
        parts.append(txt(pf_x0 - 10, ry + 20, lbl, size=11.5, weight="700", fill=t["ink"], anchor="end", mono=True))
        wt = (tp_v / pf_max) * pf_max_w
        wv = (vl_v / pf_max) * pf_max_w
        parts.append(f'<rect x="{pf_x0}" y="{ry + 2}" width="{wt:.1f}" height="15" rx="4" fill="url(#gradCyan_{theme_name})"/>')
        parts.append(txt(pf_x0 + wt + 6, ry + 13.5, f"{tp_v:,}", size=10.5, weight="700", fill=t["tp_cyan"], mono=True))
        parts.append(f'<rect x="{pf_x0}" y="{ry + 21}" width="{wv:.1f}" height="13" rx="4" fill="{t["baseline"]}"/>')
        parts.append(txt(pf_x0 + wv + 6, ry + 31.5, f"{vl_v:,}", size=10, fill=t["muted"], mono=True))
        parts.append(pill(rx + rw - 66, ry + 8, 54, 20, badge, bg=t["accent_green_bg"], bd=t["accent_green_bd"], ink=t["accent_green"], size=9.5))

    parts.append(txt(28, H - 10, "Measured 2026-12-25 on 1× MetaX C550 (Mars X203, 64 GB HBM2e, HPCC 3.8.2.5) · TensorPlay main + MegaInfer vs vLLM 0.28.0 + vllm-mars", size=10, fill=t["muted"]))
    parts.append("</svg>")
    return "\n".join(parts)


def render_8b_train_figure(theme_name: str) -> str:
    t = THEMES[theme_name]
    W, H = 1180, 540
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        "<defs>",
        f'  <linearGradient id="gradCyan2_{theme_name}" x1="0" y1="0" x2="1" y2="0">',
        f'    <stop offset="0%" stop-color="{t["tp_cyan"]}"/>',
        f'    <stop offset="100%" stop-color="{t["tp_cyan_end"]}"/>',
        "  </linearGradient>",
        f'  <linearGradient id="gradNavy2_{theme_name}" x1="0" y1="0" x2="1" y2="0">',
        f'    <stop offset="0%" stop-color="{t["tp_navy"]}"/>',
        f'    <stop offset="100%" stop-color="{t["tp_navy_end"]}"/>',
        "  </linearGradient>",
        "</defs>",
        f'<rect x="0.5" y="0.5" width="{W-1}" height="{H-1}" rx="14" fill="{t["bg"]}" stroke="{t["border"]}" stroke-width="1"/>',
    ]

    parts.append(pill(28, 22, 272, 22, "CHIP SATURATION · TRAINING · RL", bg=t["kicker_bg"], bd=t["kicker_bd"], ink=t["kicker_ink"], size=10.5))
    parts.append(txt(28, 68, "Qwen3-8B Hardware Roofline & MegaTrain / MegaRL Scaling on C550", size=22, weight="700", fill=t["ink"]))
    parts.append(txt(28, 88, "1× MetaX C550 (1,500 GB/s HBM2e · 270 TFLOP/s BF16 · 450W TDP) · Native mha_fwd_kvcache, GQA with_lse & Fused Linear CE", size=12.5, fill=t["muted"]))

    # Left Panel: Qwen3-8B HBM2e Bandwidth Saturation
    lx, ly, lw, lh = 28, 108, 562, 404
    parts.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="12" fill="{t["card"]}" stroke="{t["border"]}" stroke-width="1"/>')
    parts.append(txt(lx + 18, ly + 28, "Qwen3-8B (16.38 GB BF16) — HBM2e Bandwidth Saturation", size=14.5, weight="700", fill=t["ink"]))
    parts.append(txt(lx + 18, ly + 45, "Effective bandwidth during CUDA Graph decode vs 1,500 GB/s hardware peak", size=11, fill=t["muted"]))

    bx0, bmax_w, max_bw = lx + 72, 345.0, 1550.0
    # 1500 GB/s peak reference line
    ceil_x = bx0 + (1500.0 / max_bw) * bmax_w
    parts.append(f'<line x1="{ceil_x:.1f}" y1="{ly + 62}" x2="{ceil_x:.1f}" y2="{ly + 292}" stroke="{t["ceiling"]}" stroke-width="1.5" stroke-dasharray="4,3"/>')
    parts.append(txt(ceil_x, ly + 58, "1,500 GB/s Peak", size=9.5, weight="700", fill=t["ceiling"], anchor="middle", mono=True))

    bw_rows = [
        ("B=1", 1413.7, "94.2%", "86.1 tok/s (+12.3% vs vLLM)", "420W"),
        ("B=4", 1342.6, "89.5%", "324.5 tok/s (+11.5% vs vLLM)", "398W"),
        ("B=16", 1220.8, "81.4%", "1,145 tok/s (+4.8% vs vLLM)", "94% util"),
        ("B=32", 1103.4, "73.6%", "1,990 tok/s (99.8% of vLLM)", "350W"),
        ("B=64", 973.2, "64.9%", "3,261 tok/s (99% util)", "385W"),
    ]
    for idx, (lbl, bw, pct, note, hw) in enumerate(bw_rows):
        ry = ly + 72 + idx * 44
        wbar = (bw / max_bw) * bmax_w
        parts.append(txt(bx0 - 10, ry + 16, lbl, size=12, weight="700", fill=t["ink"], anchor="end", mono=True))
        parts.append(f'<rect x="{bx0}" y="{ry + 2}" width="{bmax_w}" height="20" rx="5" fill="{t["card_alt"]}"/>')
        parts.append(f'<rect x="{bx0}" y="{ry + 2}" width="{wbar:.1f}" height="20" rx="5" fill="url(#gradCyan2_{theme_name})"/>')
        parts.append(txt(bx0 + 10, ry + 16, f"{bw:,.1f} GB/s ({pct})", size=10.5, weight="700", fill="#FFFFFF" if theme_name == "light" else "#0D1117", mono=True))
        parts.append(txt(bx0 + bmax_w + 12, ry + 16, hw, size=10.5, weight="600", fill=t["ink_2"], mono=True))
        parts.append(txt(bx0, ry + 34, note, size=10, fill=t["ink_2"], mono=True))

    # Bottom compute saturation card inside left panel
    parts.append(f'<rect x="{lx + 16}" y="{ly + 306}" width="{lw - 32}" height="82" rx="9" fill="{t["card_alt"]}" stroke="{t["border"]}" stroke-width="1"/>')
    parts.append(txt(lx + 30, ly + 327, "Qwen3-8B Compute Saturation & Cold Start", size=12, weight="700", fill=t["ink"]))
    stats_8b = [
        ("215.2 TF", "79.7% BF16 Peak (8×2048)"),
        ("423W / 450W", "97% GPU-Util · 13,670 tok/s"),
        ("20.05 s", "8.33× faster cold start vs vLLM"),
    ]
    for i, (sv, sl) in enumerate(stats_8b):
        sx = lx + 30 + i * 172
        parts.append(txt(sx, ly + 354, sv, size=15, weight="700", fill=t["tp_cyan"], mono=True))
        parts.append(txt(sx, ly + 372, sl, size=9.8, fill=t["muted"]))

    # Right Panel: MegaTrain + MegaRL
    rx, rw = 606, 546
    parts.append(f'<rect x="{rx}" y="{ly}" width="{rw}" height="{lh}" rx="12" fill="{t["card"]}" stroke="{t["border"]}" stroke-width="1"/>')
    parts.append(txt(rx + 18, ly + 28, "MegaTrain Next-Gen (Fused Linear CE + GQA with_lse)", size=14.5, weight="700", fill=t["ink"]))
    parts.append(txt(rx + 18, ly + 45, "Wave 15 vs Wave 14 on 1× C550 64 GB · Single-forward GQA backward (0.00000 diff)", size=11, fill=t["muted"]))

    tr_cards = [
        (
            "Qwen3-0.6B Full-Param (Eager 16K, No GradCkpt)",
            16581, 19948, 22000, "+20.3% tok/s",
            "59.8 TF MFU · 42.1 GB · 95% util · 341W · 32K loss 10.99→0.001",
        ),
        (
            "Qwen3-4B Full-Param BF16 (16K, GA=2)",
            3059, 3742, 4200, "+22.3% · -10.65 GB",
            "115.6 TF HFU (42.8%) · 58.0 GB (unlocked from OOM) · 92% util · 368W",
        ),
        (
            "Qwen3-8B LoRA r=16 BF16 (16K, GA=2)",
            2488, 2787, 3200, "+12.0% · -10.60 GB",
            "132.3 TF HFU (49.0% peak) · 45.1 GB · 4K Eager unlocked · 93% util · 381W",
        ),
    ]
    for idx, (title, v_old, v_new, v_cap, badge, sub) in enumerate(tr_cards):
        cy = ly + 62 + idx * 80
        parts.append(f'<rect x="{rx + 16}" y="{cy}" width="{rw - 32}" height="70" rx="8" fill="{t["card_alt"]}" stroke="{t["border"]}" stroke-width="1"/>')
        parts.append(txt(rx + 28, cy + 19, title, size=11.5, weight="700", fill=t["ink"]))
        parts.append(pill(rx + rw - 156, cy + 7, 130, 19, badge, bg=t["accent_green_bg"], bd=t["accent_green_bd"], ink=t["accent_green"], size=9.5))

        tbx, tbw = rx + 28, 304.0
        w_old = (v_old / v_cap) * tbw
        w_new = (v_new / v_cap) * tbw
        parts.append(f'<rect x="{tbx}" y="{cy + 27}" width="{w_new:.1f}" height="10" rx="3" fill="url(#gradNavy2_{theme_name})"/>')
        parts.append(txt(tbx + w_new + 6, cy + 35.5, f"Wave 15: {v_new:,} tok/s", size=9.8, weight="700", fill=t["tp_navy"], mono=True))
        parts.append(f'<rect x="{tbx}" y="{cy + 40}" width="{w_old:.1f}" height="8" rx="3" fill="{t["baseline"]}"/>')
        parts.append(txt(tbx + w_old + 6, cy + 47, f"Wave 14: {v_old:,}", size=9.2, fill=t["muted"], mono=True))
        parts.append(txt(rx + 28, cy + 62, sub, size=9.5, fill=t["muted"]))

    # Bottom MegaRL Closed-Loop Card inside Right Panel
    mry = ly + 306
    parts.append(f'<rect x="{rx + 16}" y="{mry}" width="{rw - 32}" height="82" rx="9" fill="{t["tier3_bg"]}" stroke="{t["tier3_bd"]}" stroke-width="1"/>')
    parts.append(txt(rx + 30, mry + 22, "MegaRL Closed-Loop GRPO Verified on ARM64 MetaX C550", size=12, weight="700", fill=t["ink"]))
    parts.append(pill(rx + rw - 88, mry + 9, 60, 20, "PASS", bg=t["accent_green_bg"], bd=t["accent_green_bd"], ink=t["accent_green"], size=10))
    steps_rl = [
        ("1. MegaInfer Rollout", "16 trajs · 732 tok"),
        ("2. MegaRL Verify+Adv", "reward 0.375 · GRPO"),
        ("3. MegaTrain Update", "512 ms · LoRA export"),
    ]
    for i, (st_t, st_s) in enumerate(steps_rl):
        sx = rx + 30 + i * 168
        parts.append(f'<rect x="{sx}" y="{mry + 33}" width="152" height="38" rx="6" fill="{t["pill_bg"]}" stroke="{t["tier3_bd"]}" stroke-width="1"/>')
        parts.append(txt(sx + 10, mry + 49, st_t, size=10, weight="700", fill=t["ink"]))
        parts.append(txt(sx + 10, mry + 63, st_s, size=9.5, fill=t["muted"], mono=True))
        if i < 2:
            ax = sx + 155
            parts.append(txt(ax + 4, mry + 56, "→", size=13, weight="700", fill=t["accent_green"], anchor="middle"))

    parts.append(txt(28, H - 10, "Hardware telemetry captured via live ht-smi sampling · Full-stack validation on 1× C550 & 2× MarsLink C550 (43.91 GB/s HCCL all_reduce)", size=10, fill=t["muted"]))
    parts.append("</svg>")
    return "\n".join(parts)


def render_arch_figure(theme_name: str) -> str:
    t = THEMES[theme_name]
    W, H = 1180, 474
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        f'<rect x="0.5" y="0.5" width="{W-1}" height="{H-1}" rx="14" fill="{t["bg"]}" stroke="{t["border"]}" stroke-width="1"/>',
    ]

    parts.append(pill(28, 20, 260, 22, "ZERO FORK · SINGLE \"CUDA\" SURFACE", bg=t["kicker_bg"], bd=t["kicker_bd"], ink=t["kicker_ink"], size=10.5))
    parts.append(txt(28, 64, "TensorPlay Mega Full-Stack Architecture on MetaX (HPCC / MACA)", size=21, weight="700", fill=t["ink"]))

    tiers = [
        (
            82, 86, t["tier1_bg"], t["tier1_bd"], "MEGA ECOSYSTEM",
            [
                ("MegaInfer", "Continuous batching · CUDA Graph self-loop", "Radix prefix cache · Multi-LoRA · OpenAI API"),
                ("megaTrain", "Fused Linear CE · GQA with_lse backward", "GradCkpt · Fused AdamW · DDP / FSDP"),
                ("megaRL", "GRPO / PPO / DAPO · StalenessBudget", "MegaInfer rollout ↔ MegaTrain weight sync"),
            ],
        ),
        (
            182, 86, t["tier2_bg"], t["tier2_bd"], "TENSORPLAY CORE",
            [
                ("p10 C++20 Core", "128-bit lock-free dispatcher", "64-wave kernels · 223.5 MB libp10"),
                ("tpx Autograd", "Explicit DAG backward engine", "GQA with_lse single-forward bwd"),
                ("stax Compiler", "tp.compile · 64-lane Triton", "Zero graph-break LLM blocks"),
                ("VMM & Distributed", "VMMArena 2 MiB · CUDA IPC", "ProcessGroupNCCL (HCCL/MCCL)"),
            ],
        ),
        (
            282, 86, t["tier3_bg"], t["tier3_bd"], "HPCC / MACA SDK",
            [
                ("libhcFlashAttn", "mha_fwd_kvcache (split-KV)", "mha_varlen_fwd · GQA fwd/bwd"),
                ("libhcblas / Lt", "270.8 TFLOP/s FP16 GEMM", "193.9 TF FP8 BlockWise GEMM"),
                ("libhctlassEx", "Zero-copy Grouped GEMM", "Hardware-native MoE dispatch"),
                ("hcdnn · hccl · hcpti", "Conv / Norm · Profiler traces", "43.91 GB/s MarsLink all_reduce"),
            ],
        ),
        (
            382, 64, t["tier4_bg"], t["tier4_bd"], "METAX SILICON",
            [
                ("MetaX C550 (Mars X203 · htcore1002)", "64 GB HBM2e · 1,500 GB/s · 270 TF BF16 · 450W TDP · MarsLink HT", ""),
                ("MetaX C500 (xcore1000)", "64 GB HBM · MACA 3.3.0 (mxcc) · Shared in-tree CUDA kernel surface", ""),
            ],
        ),
    ]

    for ty, th, bg, bd, label, boxes in tiers:
        parts.append(f'<rect x="28" y="{ty}" width="1124" height="{th}" rx="10" fill="{bg}" stroke="{bd}" stroke-width="1.2"/>')
        parts.append(txt(42, ty + th / 2 + 4, label, size=10.5, weight="700", fill=t["ink_2"], mono=True))
        bx0 = 186.0
        avail = 1124 - (bx0 - 28) - 14
        gap = 10.0
        bw = (avail - gap * (len(boxes) - 1)) / len(boxes)
        for i, (bt, line1, line2) in enumerate(boxes):
            bx = bx0 + i * (bw + gap)
            bh = th - 16
            by = ty + 8
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="7" fill="{t["pill_bg"]}" stroke="{t["border"]}" stroke-width="1"/>')
            if line2:
                parts.append(txt(bx + 12, by + 20, bt, size=12, weight="700", fill=t["ink"]))
                parts.append(txt(bx + 12, by + 39, line1, size=10, fill=t["ink_2"]))
                parts.append(txt(bx + 12, by + 55, line2, size=9.8, fill=t["muted"]))
            else:
                parts.append(txt(bx + 12, by + 19, bt, size=12, weight="700", fill=t["ink"]))
                parts.append(txt(bx + 12, by + 37, line1, size=10, fill=t["muted"]))

    # Downward flow connectors between tiers
    for cy in (168, 268, 368):
        for ax in (360, 660, 960):
            parts.append(f'<line x1="{ax}" y1="{cy}" x2="{ax}" y2="{cy + 14}" stroke="{t["tp_cyan"]}" stroke-width="1.8"/>')
            parts.append(f'<polygon points="{ax-4},{cy+9} {ax+4},{cy+9} {ax},{cy+15}" fill="{t["tp_cyan"]}"/>')

    parts.append(txt(28, H - 10, "In-tree USE_METAX=ON backend · Compiled via htcc/mxcc through tools/cu-bridge · Same tensorplay.cuda API across multiple hardware families", size=10, fill=t["muted"]))
    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for theme in ("light", "dark"):
        (OUT_DIR / f"metax-c550-qwen3-06b-{theme}.svg").write_text(render_06b_figure(theme), encoding="utf-8")
        (OUT_DIR / f"metax-c550-8b-and-train-{theme}.svg").write_text(render_8b_train_figure(theme), encoding="utf-8")
        (OUT_DIR / f"metax-c550-architecture-{theme}.svg").write_text(render_arch_figure(theme), encoding="utf-8")
    print(f"Generated 6 SVG figures in {OUT_DIR}")


if __name__ == "__main__":
    main()
