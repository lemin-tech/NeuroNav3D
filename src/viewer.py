"""Visionneuse 3D native PyVista pour les maillages STL de NeuroNav 3D.

Usage :
    python -m src.viewer --meshes-dir results/meshes \
        --patient BraTS20_Training_348 --tag pred
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pyvista as pv

COLORS = {"WT": "#e74c3c", "TC": "#f1c40f", "ET": "#2ecc71", "ED": "#3498db"}


def load_mesh(path: Path) -> pv.PolyData:
    mesh = pv.read(str(path))
    try:
        mesh = mesh.smooth(n_iter=20)
    except Exception:
        pass
    return mesh


def main() -> None:
    parser = argparse.ArgumentParser(description="Visionneuse 3D NeuroNav")
    parser.add_argument("--meshes-dir", required=True)
    parser.add_argument("--patient", required=True)
    parser.add_argument("--tag", choices=["pred", "gt"], default="pred")
    parser.add_argument("--opacity", type=float, default=0.4)
    args = parser.parse_args()

    meshes_dir = Path(args.meshes_dir)
    plotter = pv.Plotter()
    for region, color in COLORS.items():
        path = meshes_dir / f"{args.patient}_{region}_{args.tag}.stl"
        if not path.exists():
            continue
        plotter.add_mesh(
            load_mesh(path),
            color=color,
            opacity=args.opacity,
            label=region,
            smooth_shading=True,
        )
    plotter.add_legend()
    plotter.add_axes()
    plotter.show_bounds(grid="back", location="outer")
    plotter.show(title=f"NeuroNav 3D — {args.patient} ({args.tag})")


if __name__ == "__main__":
    main()
