"""Ablation LCC sur les prédictions 2D du jeu de test.

Recalcule les masques 2D des 23 patients de test, applique les variantes de
post-traitement de ``src.postprocess`` et écrit les métriques par patient.

Exemple :
    python scripts/ablation_2d.py --max-patients 1
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch

from src.data import REGIONS, load_patient, regions, volume_cm3
from src.metrics import dice, hd95
from src.models import UNet2D
from src.postprocess import VARIANTS, postprocess
from src.predict import predict_2d

DEFAULT_ZIPS = ROOT / "local_data" / "NeuroNav3D" / "02_PREPROCESSING"
DEFAULT_SPLITS = DEFAULT_ZIPS / "splits_150.json"
DEFAULT_CKPT = ROOT / "local_data" / "NeuroNav3D" / "03_MODELS" / "2d_best.pth"
DEFAULT_OUT = ROOT / "postproc_ablation_2d.csv"
DEFAULT_SUMMARY = ROOT / "postproc_ablation_2d_summary.csv"


def load_from_zips(patient_id: str, zip_dir: Path) -> dict:
    """Charge un .npz situé dans l'une des archives de prétraitement."""
    wanted = f"{patient_id}.npz"
    for archive in sorted(zip_dir.glob("*.zip")):
        with zipfile.ZipFile(archive) as zf:
            if wanted in zf.namelist():
                with zf.open(wanted) as handle:
                    return load_patient(io.BytesIO(handle.read()))
    raise FileNotFoundError(f"{wanted} introuvable dans {zip_dir}")


def region_metrics(pred_regions: dict, patient: dict) -> dict[str, float]:
    """Dice, HD95 et erreur absolue de volume pour chaque région."""
    gt = regions(patient["label"])
    out: dict[str, float] = {}
    for r in REGIONS:
        p, g = pred_regions[r], gt[r]
        vg = volume_cm3(g, patient["scale_mm3"])
        vp = volume_cm3(p, patient["scale_mm3"])
        out[f"{r}_dice"] = dice(p, g)
        out[f"{r}_hd95_mm"] = hd95(p, g, patient["spacing"])
        out[f"{r}_vol_abs_err_pct"] = abs(vp - vg) / vg * 100 if vg > 0 else np.nan
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip-dir", type=Path, default=DEFAULT_ZIPS)
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--max-patients", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--restart", action="store_true", help="ignore les résultats partiels")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    device = torch.device(args.device)
    model = UNet2D(4, 4, 32)
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"] if isinstance(ck, dict) and "model" in ck else ck)
    model.to(device).eval()

    split = json.loads(args.splits.read_text(encoding="utf-8"))
    patients = split["test"]
    if args.max_patients:
        patients = patients[: args.max_patients]

    done: set[str] = set()
    all_rows: list[dict] = []
    if args.out.exists() and not args.restart:
        previous = pd.read_csv(args.out)
        done = set(previous["patient"].astype(str))
        all_rows = previous.to_dict("records")
        patients = [p for p in patients if p not in done]
        print(f"Reprise : {len(done)} patients déjà calculés.", flush=True)

    for i, pid in enumerate(patients, start=1):
        rows: list[dict] = []
        patient = load_from_zips(pid, args.zip_dir)
        pred = predict_2d(model, patient["image"], device, batch_size=args.batch_size)
        for variant in VARIANTS:
            rows.append(
                {
                    "patient": pid,
                    "variant": variant,
                    **region_metrics(postprocess(pred, variant), patient),
                }
            )
        all_rows.extend(rows)
        pd.DataFrame(all_rows).to_csv(args.out, index=False)
        print(f"[{i}/{len(patients)}] {pid}", flush=True)

    df = pd.DataFrame(all_rows)
    df.to_csv(args.out, index=False)

    summary = []
    for variant in VARIANTS:
        sub = df[df["variant"] == variant]
        for r in REGIONS:
            summary.append(
                {
                    "variant": variant,
                    "region": r,
                    "dice_mean": sub[f"{r}_dice"].mean(),
                    "dice_median": sub[f"{r}_dice"].median(),
                    "hd95_median_mm": sub[f"{r}_hd95_mm"].median(),
                    "vol_abs_err_mean_pct": sub[f"{r}_vol_abs_err_pct"].mean(),
                }
            )
    sdf = pd.DataFrame(summary)
    sdf.to_csv(args.summary, index=False)
    print(f"\nDice global : " + ", ".join(
        f"{v} {df.loc[df['variant'] == v, [f'{r}_dice' for r in REGIONS]].to_numpy().mean():.4f}"
        for v in VARIANTS
    ))
    print(sdf.round(4).to_string(index=False))
    print(f"\nÉcrits : {args.out} ; {args.summary}")


if __name__ == "__main__":
    main()
