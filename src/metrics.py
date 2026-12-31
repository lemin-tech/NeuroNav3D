"""Métriques de segmentation : Dice, HD95 et volumes."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from .data import REGIONS, regions, volume_cm3

STRUCT = np.ones((3, 3, 3), dtype=bool)


def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    """Dice. Deux masques vides valent 1,0 ; un seul vide vaut 0,0."""
    p = np.asarray(pred, dtype=bool)
    g = np.asarray(gt, dtype=bool)
    if not p.any() and not g.any():
        return 1.0
    return float(2 * np.logical_and(p, g).sum() / (p.sum() + g.sum()))


def surface(mask: np.ndarray) -> np.ndarray:
    """Voxels de surface (masque moins son érosion 3×3×3)."""
    m = np.asarray(mask, dtype=bool)
    return m & ~ndimage.binary_erosion(m, structure=STRUCT, border_value=0)


def hd95(pred: np.ndarray, gt: np.ndarray, spacing: tuple) -> float:
    """95e percentile des distances de surface symétriques, en mm."""
    p = np.asarray(pred, dtype=bool)
    g = np.asarray(gt, dtype=bool)
    if not p.any() and not g.any():
        return 0.0
    if not p.any() or not g.any():
        return float("nan")
    ps, gs = surface(p), surface(g)
    dt_g = ndimage.distance_transform_edt(~gs, sampling=spacing)
    dt_p = ndimage.distance_transform_edt(~ps, sampling=spacing)
    d = np.concatenate([dt_g[ps], dt_p[gs]])
    return float(np.percentile(d, 95))


def evaluate_regions(
    pred: np.ndarray, gt: np.ndarray, spacing: tuple, scale_mm3: float
) -> dict[str, dict[str, float]]:
    """Dice, HD95 et volumes par région (WT, TC, ET, ED)."""
    pr, gr = regions(pred), regions(gt)
    out: dict[str, dict[str, float]] = {}
    for r in REGIONS:
        vg = volume_cm3(gr[r], scale_mm3)
        vp = volume_cm3(pr[r], scale_mm3)
        out[r] = {
            "dice": dice(pr[r], gr[r]),
            "hd95": hd95(pr[r], gr[r], spacing),
            "vol_gt_cm3": vg,
            "vol_pred_cm3": vp,
            "vol_rel_err_pct": (vp - vg) / vg * 100 if vg > 0 else float("nan"),
            "vol_abs_err_pct": abs(vp - vg) / vg * 100 if vg > 0 else float("nan"),
        }
    return out
