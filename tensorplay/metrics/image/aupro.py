"""Area Under the Per-Region Overlap (AUPRO) metric for pixel-level anomaly localization."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, List, Optional, Union

from tensorplay import Tensor

from tensorplay.metrics.functional.image.aupro import area_under_per_region_overlap
from tensorplay.metrics.metric import Metric
from tensorplay.metrics.utilities.data import dim_zero_cat
from tensorplay.metrics.utilities.plot import _AX_TYPE, _PLOT_OUT_TYPE


class AreaUnderPerRegionOverlap(Metric):
    """Compute normalized Area Under the Per-Region Overlap (AUPRO) up to ``fpr_limit``.

    Follows the standard MVTec AD / anomalib protocol: 8-connected ground-truth
    anomaly regions across the evaluated dataset, per-region overlap averaged
    equally across regions, curve linearly interpolated at ``fpr_limit`` (default
    ``0.3``), and trapezoidal area normalized by ``fpr_limit``.
    """

    full_state_update: bool = False
    is_differentiable: bool = False
    higher_is_better: bool = True
    plot_lower_bound: float = 0.0
    plot_upper_bound: float = 1.0
    preds: List[Tensor]
    target: List[Tensor]

    def __init__(self, fpr_limit: float = 0.3, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        if not 0.0 < fpr_limit <= 1.0:
            raise ValueError(f"Expected fpr_limit in (0, 1], got {fpr_limit}")
        self.fpr_limit = float(fpr_limit)
        self.add_state("preds", default=[], dist_reduce_fx="cat")
        self.add_state("target", default=[], dist_reduce_fx="cat")

    def update(self, preds: Tensor, target: Tensor) -> None:
        """Accumulate anomaly score maps ``[N, (1,) H, W]`` and binary masks ``[N, (1,) H, W]``."""

        p = preds.squeeze(1) if preds.ndim == 4 and preds.shape[1] == 1 else preds
        t = target.squeeze(1) if target.ndim == 4 and target.shape[1] == 1 else target
        if p.ndim == 2:
            p = p.unsqueeze(0)
        if t.ndim == 2:
            t = t.unsqueeze(0)
        self.preds.append(p.detach())
        self.target.append(t.detach())

    def compute(self) -> Tensor:
        """Compute normalized AUPRO over all accumulated maps and masks."""

        all_preds = dim_zero_cat(self.preds)
        all_target = dim_zero_cat(self.target)
        return area_under_per_region_overlap(all_preds, all_target, fpr_limit=self.fpr_limit)

    def plot(
        self, val: Optional[Union[Tensor, Sequence[Tensor]]] = None, ax: Optional[_AX_TYPE] = None
    ) -> _PLOT_OUT_TYPE:
        return self._plot(val, ax)


AUPRO = AreaUnderPerRegionOverlap

__all__ = ["AUPRO", "AreaUnderPerRegionOverlap"]
