import numpy as np
import pytest

pytest.importorskip("skimage")
pytest.importorskip("trimesh")

from src.reconstruct import build_mesh, export_stl


def test_build_mesh_empty_returns_none():
    assert build_mesh(np.zeros((10, 10, 10), dtype=bool), (1.0, 1.0, 1.0)) is None


def test_build_mesh_cube():
    m = np.zeros((12, 12, 12), dtype=bool)
    m[3:9, 3:9, 3:9] = True
    verts, faces = build_mesh(m, (1.0, 1.0, 1.0))
    assert len(verts) > 0
    assert len(faces) > 0
    assert verts.min() >= 2.4
    assert verts.max() <= 9.6


def test_export_stl(tmp_path):
    m = np.zeros((12, 12, 12), dtype=bool)
    m[3:9, 3:9, 3:9] = True
    mesh = build_mesh(m, (1.0, 1.0, 1.0))
    out = tmp_path / "cube.stl"
    export_stl(mesh, out)
    assert out.exists()
    assert out.stat().st_size > 0
