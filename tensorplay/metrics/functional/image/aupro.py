"""Functional Area Under the Per-Region Overlap (AUPRO) metric for anomaly localization."""

from __future__ import annotations

import numpy as np
import tensorplay as tp
from tensorplay import Tensor

try:
    from scipy import ndimage as _ndi
except ImportError:  # pragma: no cover
    _ndi = None


def _label_8conn_fallback(mask_2d: np.ndarray) -> tuple[np.ndarray, int]:
    """Pure-NumPy/Python 8-connected component labeling fallback when SciPy is unavailable."""

    h, w = mask_2d.shape
    labels = np.zeros((h, w), dtype=np.int64)
    parent: list[int] = [0]
    next_label = 1

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for y in range(h):
        for x in range(w):
            if not mask_2d[y, x]:
                continue
            neighbors: list[int] = []
            if y > 0:
                if x > 0 and labels[y - 1, x - 1] > 0:
                    neighbors.append(int(labels[y - 1, x - 1]))
                if labels[y - 1, x] > 0:
                    neighbors.append(int(labels[y - 1, x]))
                if x + 1 < w and labels[y - 1, x + 1] > 0:
                    neighbors.append(int(labels[y - 1, x + 1]))
            if x > 0 and labels[y, x - 1] > 0:
                neighbors.append(int(labels[y, x - 1]))
            if not neighbors:
                labels[y, x] = next_label
                parent.append(next_label)
                next_label += 1
            else:
                root = min(neighbors)
                labels[y, x] = root
                for nb in neighbors:
                    union(root, nb)

    remap: dict[int, int] = {}
    count = 0
    for y in range(h):
        for x in range(w):
            v = int(labels[y, x])
            if v > 0:
                r = find(v)
                if r not in remap:
                    count += 1
                    remap[r] = count
                labels[y, x] = remap[r]
    return labels, count


def connected_component_labels(masks: Tensor) -> Tensor:
    """Assign globally unique 8-connected region IDs ``1..R`` across a ``[N, H, W]`` binary mask batch."""

    if masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks.squeeze(1)
    if masks.ndim == 2:
        masks = masks.unsqueeze(0)
    if masks.ndim != 3:
        raise ValueError(f"Expected binary masks of shape (N, H, W) or (N, 1, H, W), got {tuple(masks.shape)}")
    arr = masks.detach().cpu().numpy().astype(bool)
    out = np.zeros(arr.shape, dtype=np.int64)
    offset = 0
    structure = np.ones((3, 3), dtype=bool)
    for i in range(arr.shape[0]):
        if _ndi is not None:
            lab, num = _ndi.label(arr[i], structure=structure)
        else:
            lab, num = _label_8conn_fallback(arr[i])
        if num > 0:
            out[i] = np.where(lab > 0, lab + offset, 0)
            offset += int(num)
    return tp.from_numpy(out)


def pro_curve(
    region_labels: Tensor,
    preds: Tensor,
    fpr_limit: float = 0.3,
) -> tuple[Tensor, Tensor]:
    """Compute the Per-Region Overlap (PRO) vs FPR curve truncated at ``fpr_limit``."""

    if not 0.0 < fpr_limit <= 1.0:
        raise ValueError(f"Expected fpr_limit in (0, 1], got {fpr_limit}")
    labels = region_labels.reshape(-1).long().cpu()
    scores = preds.detach().reshape(-1).float().cpu()
    if labels.numel() != scores.numel():
        raise ValueError(
            f"Mismatched element counts: preds has {scores.numel()}, masks has {labels.numel()}"
        )
    background = labels == 0
    num_bg = background.float().sum()
    max_label = int(labels.max().item()) if labels.numel() > 0 else 0
    if float(num_bg.item()) == 0.0 or max_label == 0:
        return tp.tensor([0.0, fpr_limit], dtype=tp.float32), tp.tensor([0.0, 0.0], dtype=tp.float32)

    sizes = tp.bincount(labels, minlength=max_label + 1).float()
    num_regions = (sizes[1:] > 0).float().sum()
    fg = labels > 0
    pro_change = tp.zeros_like(scores)
    pro_change[fg] = 1.0 / sizes[labels[fg]]

    order = tp.argsort(scores, descending=True)
    fpr = (tp.cumsum(background.float()[order], 0) / num_bg).clamp_(max=1.0)
    pro = (tp.cumsum(pro_change[order], 0) / num_regions).clamp_(max=1.0)
    sorted_scores = scores[order]

    keep = tp.ones_like(sorted_scores, dtype=tp.bool)
    if sorted_scores.numel() > 1:
        keep[:-1] = sorted_scores[:-1] != sorted_scores[1:]
    fpr = tp.cat([tp.zeros(1, dtype=tp.float32), fpr[keep]])
    pro = tp.cat([tp.zeros(1, dtype=tp.float32), pro[keep]])

    sel = fpr <= fpr_limit
    if not bool(sel.any().item()):
        return tp.tensor([0.0, fpr_limit], dtype=tp.float32), tp.tensor([0.0, 0.0], dtype=tp.float32)
    last_idx = int(tp.nonzero(sel)[-1, 0].item())
    if float(fpr[last_idx].item()) < fpr_limit and last_idx + 1 < fpr.numel():
        f0, f1 = fpr[last_idx], fpr[last_idx + 1]
        p0, p1 = pro[last_idx], pro[last_idx + 1]
        p_lim = p0 + (p1 - p0) * (fpr_limit - f0) / (f1 - f0)
        return (
            tp.cat([fpr[: last_idx + 1], tp.tensor([fpr_limit], dtype=tp.float32)]),
            tp.cat([pro[: last_idx + 1], p_lim.view(1)]),
        )
    return fpr[: last_idx + 1], pro[: last_idx + 1]


def area_under_per_region_overlap(
    preds: Tensor,
    target: Tensor,
    fpr_limit: float = 0.3,
) -> Tensor:
    """Compute normalized Area Under the Per-Region Overlap (AUPRO) in ``[0, 1]``."""

    if preds.ndim == 4 and preds.shape[1] == 1:
        preds = preds.squeeze(1)
    if preds.ndim == 2:
        preds = preds.unsqueeze(0)
    labels = connected_component_labels(target)
    fpr, pro = pro_curve(labels, preds, fpr_limit=fpr_limit)
    fpr, order = tp.sort(fpr, stable=True)
    denom = fpr[-1].clamp_min(1e-12)
    return (tp.trapz(pro[order], fpr) / denom).to(dtype=tp.float32, device=preds.device)


__all__ = [
    "area_under_per_region_overlap",
    "connected_component_labels",
    "pro_curve",
]
