"""Évaluation CLI : inférence sur le split test + métriques par région.

Exemple :
    python -m src.evaluate --data-dir preprocessed --splits splits_150.json \
        --checkpoint 2d_best.pth --model 2d --out 2d_test_metrics.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

from .data import load_patient, load_splits
from .metrics import evaluate_regions
from .models import UNet2D, build_unet3d
from .predict import predict_2d, predict_3d


def load_model(model_name: str, checkpoint: str, device: torch.device) -> torch.nn.Module:
    model = UNet2D(4, 4, 32) if model_name == "2d" else build_unet3d(4, 4)
    ck = torch.load(checkpoint, map_location=device, weights_only=False)
    state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    model.load_state_dict(state)
    return model.to(device).eval()


def main() -> None:
    parser = argparse.ArgumentParser(description="Évaluation test NeuroNav 3D")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--splits", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model", choices=["2d", "3d"], required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    model = load_model(args.model, args.checkpoint, device)
    splits = load_splits(args.splits)
    data_dir = Path(args.data_dir)

    rows = []
    for pid in splits["test"]:
        patient = load_patient(data_dir / f"{pid}.npz")
        if args.model == "2d":
            pred = predict_2d(model, patient["image"], device)
        else:
            pred = predict_3d(model, patient["image"], device)
        metrics = evaluate_regions(
            pred, patient["label"], patient["spacing"], patient["scale_mm3"]
        )
        for region, values in metrics.items():
            rows.append({"patient": pid, "region": region, **values})

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    summary = df.groupby("region")[
        ["dice", "hd95", "vol_rel_err_pct", "vol_abs_err_pct"]
    ].mean().round(3)
    print(summary.to_string())
    print(f"\nÉcrit : {args.out}")


if __name__ == "__main__":
    main()
