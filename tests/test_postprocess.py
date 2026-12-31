import numpy as np

from src.data import regions
from src.postprocess import postprocess


def _seg_with_satellite() -> np.ndarray:
    seg = np.zeros((24, 24, 24), dtype=np.uint8)
    seg[8:16, 8:16, 8:16] = 2
    seg[2:3, 2:3, 2:3] = 2
    return seg


def test_lcc_removes_satellite():
    out = postprocess(_seg_with_satellite(), "lcc")["WT"]
    assert not out[2, 2, 2]
    assert out[12, 12, 12]


def test_hierarchy():
    out = postprocess(_seg_with_satellite(), "lcc")
    assert not np.any(out["ET"] & ~out["TC"])
    assert not np.any(out["TC"] & ~out["WT"])


def test_fill_holes():
    seg = np.zeros((20, 20, 20), dtype=np.uint8)
    seg[5:15, 5:15, 5:15] = 2
    seg[8:12, 8:12, 8:12] = 0
    out = postprocess(seg, "lcc_fill")["WT"]
    assert out[10, 10, 10]


def test_raw_equals_regions():
    seg = _seg_with_satellite()
    out = postprocess(seg, "raw")
    ref = regions(seg)
    for region in ref:
        assert np.array_equal(out[region], ref[region])
