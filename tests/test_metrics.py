import numpy as np
import pytest

from src.data import volume_cm3
from src.metrics import dice, hd95, surface


def test_dice_identical():
    m = np.zeros((10, 10, 10), dtype=bool)
    m[2:6, 2:6, 2:6] = True
    assert dice(m, m) == pytest.approx(1.0)


def test_dice_disjoint():
    a = np.zeros((10, 10, 10), dtype=bool)
    a[0:2, 0:2, 0:2] = True
    b = np.zeros((10, 10, 10), dtype=bool)
    b[5:7, 5:7, 5:7] = True
    assert dice(a, b) == pytest.approx(0.0)


def test_dice_both_empty():
    z = np.zeros((5, 5, 5), dtype=bool)
    assert dice(z, z) == 1.0


def test_dice_one_empty():
    z = np.zeros((5, 5, 5), dtype=bool)
    a = z.copy()
    a[1, 1, 1] = True
    assert dice(a, z) == pytest.approx(0.0)


def test_hd95_identical():
    m = np.zeros((12, 12, 12), dtype=bool)
    m[3:8, 3:8, 3:8] = True
    assert hd95(m, m, (1.0, 1.0, 1.0)) == pytest.approx(0.0)


def test_hd95_one_empty_is_nan():
    z = np.zeros((8, 8, 8), dtype=bool)
    a = z.copy()
    a[2:5, 2:5, 2:5] = True
    assert np.isnan(hd95(a, z, (1.0, 1.0, 1.0)))


def test_surface_smaller_than_mask():
    m = np.zeros((10, 10, 10), dtype=bool)
    m[2:8, 2:8, 2:8] = True
    assert surface(m).sum() < m.sum()


def test_volume_scaling():
    m = np.zeros((4, 4, 4), dtype=bool)
    m[:2] = True
    assert volume_cm3(m, 1.0) == pytest.approx(32 / 1000)
