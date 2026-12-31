"""Accès aux données BraTS prétraitées (fichiers ``.npz``)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import BinaryIO

import numpy as np

REGIONS = ("WT", "TC", "ET", "ED")


def load_patient(npz_path: str | Path | BinaryIO) -> dict:
    """Charge un patient prétraité (chemin ou fichier) et calcule le spacing en mm."""
    d = np.load(npz_path, allow_pickle=False)
    label = d["label"].astype(np.uint8)
    orig_spacing = np.asarray(d["orig_spacing"], dtype=np.float64)
    orig_shape = np.asarray(d["orig_shape"], dtype=np.float64)
    spacing = tuple((orig_spacing * orig_shape / np.array(label.shape)).tolist())
    patient_id = (
        str(d["patient_id"])
        if "patient_id" in d.files
        else (Path(str(npz_path)).stem if isinstance(npz_path, (str, Path)) else "unknown")
    )
    return {
        "patient_id": patient_id,
        "image": d["image"],
        "label": label,
        "spacing": spacing,
        "scale_mm3": float(d["scale_mm3"]),
    }


def regions(seg: np.ndarray) -> dict[str, np.ndarray]:
    """Décompose un label map BraTS (0,1,2,3) en régions binaires."""
    seg = np.asarray(seg)
    return {
        "WT": np.isin(seg, [1, 2, 3]),
        "TC": np.isin(seg, [1, 3]),
        "ET": seg == 3,
        "ED": seg == 2,
    }


def volume_cm3(mask: np.ndarray, scale_mm3: float) -> float:
    """Volume en cm³ à partir du masque voxel et du volume d'un voxel."""
    return float(np.asarray(mask, dtype=bool).sum()) * float(scale_mm3) / 1000.0


def load_splits(path: str | Path) -> dict[str, list[str]]:
    """Charge ``splits_150.json`` (clés ``train``, ``val``, ``test``)."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
