"""Reconstruction 3D : marching cubes, export STL et rendu Plotly."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from skimage.measure import marching_cubes

COLORS = {"WT": "#e74c3c", "TC": "#f1c40f", "ET": "#2ecc71", "ED": "#3498db"}


def build_mesh(
    mask: np.ndarray,
    spacing: tuple[float, float, float],
    level: float = 0.5,
    step_size: int = 1,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Extrait la surface d'un masque binaire (vertices en mm, faces)."""
    m = np.asarray(mask, dtype=np.float32)
    if not m.any():
        return None
    verts, faces, _, _ = marching_cubes(
        m, level=level, spacing=spacing, step_size=step_size
    )
    return verts, faces


def export_stl(mesh: tuple[np.ndarray, np.ndarray], path: str | Path) -> None:
    """Écrit un maillage en STL via trimesh."""
    import trimesh

    verts, faces = mesh
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    trimesh.Trimesh(vertices=verts, faces=faces, process=False).export(str(path))


def plotly_figure(
    masks: dict[str, np.ndarray],
    spacing: tuple[float, float, float],
    title: str = "",
    step_size: int = 2,
):
    """Figure Plotly interactive (une trace Mesh3d par région)."""
    import plotly.graph_objects as go

    fig = go.Figure()
    for region, mask in masks.items():
        mesh = build_mesh(mask, spacing, step_size=step_size)
        if mesh is None:
            continue
        verts, faces = mesh
        fig.add_trace(
            go.Mesh3d(
                x=verts[:, 0],
                y=verts[:, 1],
                z=verts[:, 2],
                i=faces[:, 0],
                j=faces[:, 1],
                k=faces[:, 2],
                color=COLORS.get(region, "#888888"),
                opacity=0.35,
                name=region,
                flatshading=True,
                showscale=False,
            )
        )
    fig.update_layout(
        title=title,
        scene=dict(
            aspectmode="data",
            xaxis_title="x (mm)",
            yaxis_title="y (mm)",
            zaxis_title="z (mm)",
        ),
    )
    return fig
