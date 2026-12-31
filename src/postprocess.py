"""Post-traitements morphologiques et variantes d'ablation."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from .data import regions

STRUCT = np.ones((3, 3, 3), dtype=bool)
VARIANTS = ("raw", "lcc", "lcc_fill", "lcc_fill_cons")


def largest_component(mask: np.ndarray) -> np.ndarray:
    """Conserve la plus grande composante connexe 26-voisins."""
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return m
    lab, n = ndimage.label(m, structure=STRUCT)
    if n <= 1:
        return m
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    return lab == int(sizes.argmax())


def postprocess(seg: np.ndarray, variant: str = "raw") -> dict[str, np.ndarray]:
    """Applique une variante de post-traitement et renvoie les régions binaires.

    Variantes : ``raw``, ``lcc`` (hiérarchique WT → TC → ET → ED),
    ``lcc_fill`` (+ remplissage des trous WT/ED), ``lcc_fill_cons``
    (+ cohérence ``WT = TC ∪ ED``).
    """
    if variant not in VARIANTS:
        raise ValueError(f"variante inconnue : {variant}")
    r = regions(seg)
    wt, tc, et, ed = r["WT"].copy(), r["TC"].copy(), r["ET"].copy(), r["ED"].copy()
    if variant == "raw":
        return {"WT": wt, "TC": tc, "ET": et, "ED": ed}

    wt = largest_component(wt)
    tc = largest_component(tc & wt)
    et = largest_component(et & tc)
    ed = largest_component(ed & wt & ~tc)

    if variant in ("lcc_fill", "lcc_fill_cons"):
        wt = ndimage.binary_fill_holes(wt)
        ed = ndimage.binary_fill_holes(ed) & wt & ~tc
    if variant == "lcc_fill_cons":
        wt = wt | tc | et | ed
        ed = wt & ~tc
    return {"WT": wt, "TC": tc, "ET": et, "ED": ed}
