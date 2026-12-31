"""Analyses complémentaires 2D demandées par l'encadrante (version locale).

Équivalent local de ``notebooks/cellule_complementaire_2d.py`` : les chiffres
proviennent de ``local_data/.../2d_test_metrics.csv`` et de l'ablation LCC
déjà calculée par ``scripts/ablation_2d.py``.

Sorties :
    2d_stats_extended.csv
    2d_lcc_comparison.csv
    2d_test_metrics_lcc.csv
    2d_complementaire.md
    report/figures/2d_dice_boxplots.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "local_data" / "NeuroNav3D" / "04_RESULTS" / "2d_test_metrics.csv"
ABLATION = ROOT / "postproc_ablation_2d.csv"
REGIONS = ("WT", "TC", "ET", "ED")


def extended_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Moyenne, écart-type, médiane, IQR, HD95 moy/méd, erreur signée et MARE."""
    rows = []
    for region in REGIONS:
        sub = df[df["region"] == region]
        dices = pd.to_numeric(sub["dice"], errors="coerce").dropna().to_numpy()
        hd = pd.to_numeric(sub["hd95_mm"], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        ).dropna().to_numpy()
        err = pd.to_numeric(sub["vol_rel_err_pct"], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        ).dropna().to_numpy()
        rows.append(
            {
                "region": region,
                "dice_mean": dices.mean(),
                "dice_std": dices.std(),
                "dice_median": np.median(dices),
                "dice_q1": np.percentile(dices, 25),
                "dice_q3": np.percentile(dices, 75),
                "dice_min": dices.min(),
                "dice_max": dices.max(),
                "n_dice_lt_0.1": int((dices < 0.1).sum()),
                "n_total": len(dices),
                "hd95_mean": hd.mean() if len(hd) else np.nan,
                "hd95_median": np.median(hd) if len(hd) else np.nan,
                "hd95_q1": np.percentile(hd, 25) if len(hd) else np.nan,
                "hd95_q3": np.percentile(hd, 75) if len(hd) else np.nan,
                "vol_signed_mean_pct": err.mean() if len(err) else np.nan,
                "vol_mare_pct": np.abs(err).mean() if len(err) else np.nan,
            }
        )
    return pd.DataFrame(rows).set_index("region")


def boxplots(df: pd.DataFrame, out: Path) -> None:
    """Quatre panneaux Dice, un par région, avec médiane annotée."""
    fig, axes = plt.subplots(1, 4, figsize=(14, 5), constrained_layout=True)
    for ax, region in zip(axes, REGIONS):
        dices = pd.to_numeric(
            df.loc[df["region"] == region, "dice"], errors="coerce"
        ).dropna().to_numpy()
        ax.boxplot(
            dices,
            patch_artist=True,
            widths=0.5,
            boxprops={"facecolor": "#EDF3F8", "edgecolor": "#1A5276", "linewidth": 1.2},
            medianprops={"color": "#C0392B", "linewidth": 2},
            whiskerprops={"color": "#1A5276", "linewidth": 1.0},
            capprops={"color": "#1A5276", "linewidth": 1.0},
            flierprops={
                "marker": "o",
                "markerfacecolor": "#C0392B",
                "markersize": 5,
                "markeredgecolor": "none",
                "alpha": 0.7,
            },
        )
        ax.set_xticklabels([region])
        ax.set_ylim(-0.05, 1.05)
        ax.set_title(region, color="#1A5276", fontsize=12, fontweight="bold")
        ax.set_ylabel("Dice 3D" if region == "WT" else "")
        ax.grid(axis="y", linestyle=":", color="#B0B0B0", alpha=0.5)
        med = float(np.median(dices))
        ax.text(1, med + 0.04, f"med = {med:.3f}", ha="center",
                color="#C0392B", fontsize=9, fontweight="bold")
        n_zero = int((dices < 0.1).sum())
        if n_zero:
            ax.text(1, -0.04, f"n(Dice<0.1) = {n_zero}", ha="center",
                    color="#C0392B", fontsize=8, style="italic")
    fig.suptitle(
        f"Distribution des Dice 3D par région — U-Net 2D ({len(df['patient'].unique())} patients test)",
        fontsize=12.5,
        color="#1A5276",
        fontweight="bold",
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.png")
    fig.savefig(tmp, dpi=160)
    plt.close(fig)
    try:
        tmp.replace(out)
    except OSError:
        alt = out.with_name(out.stem + "_new.png")
        tmp.replace(alt)
        print(f"Attention : {out.name} etait verrouille, figure ecrite dans {alt.name}.")


def main() -> None:
    df = pd.read_csv(METRICS)
    n_test = df["patient"].nunique()
    stats = extended_stats(df)
    stats.to_csv(ROOT / "2d_stats_extended.csv")

    empty_et = df.loc[(df["region"] == "ET") & (df["vol_gt_cm3"] == 0), "patient"].tolist()
    boxplots(df, ROOT / "report" / "figures" / "2d_dice_boxplots.png")

    ablation = pd.read_csv(ABLATION)
    lcc_rows = ablation[ablation["variant"] == "lcc"].copy()
    lcc_rows["hd95_mm"] = lcc_rows["ET_hd95_mm"]
    long = []
    for _, row in lcc_rows.iterrows():
        for region in REGIONS:
            long.append(
                {
                    "patient": row["patient"],
                    "region": region,
                    "dice": row[f"{region}_dice"],
                    "hd95_mm": row[f"{region}_hd95_mm"],
                    "vol_abs_err_pct": row[f"{region}_vol_abs_err_pct"],
                }
            )
    lcc_metrics = pd.DataFrame(long)
    lcc_metrics.to_csv(ROOT / "2d_test_metrics_lcc.csv", index=False)
    stats_lcc = extended_stats(
        lcc_metrics.assign(vol_rel_err_pct=np.nan)
    )

    comp = pd.DataFrame(
        [
            {
                "region": region,
                "dice_avant": stats.loc[region, "dice_mean"],
                "dice_apres": stats_lcc.loc[region, "dice_mean"],
                "delta_dice": stats_lcc.loc[region, "dice_mean"] - stats.loc[region, "dice_mean"],
                "hd95_med_avant": stats.loc[region, "hd95_median"],
                "hd95_med_apres": stats_lcc.loc[region, "hd95_median"],
                "delta_hd95": stats_lcc.loc[region, "hd95_median"] - stats.loc[region, "hd95_median"],
            }
            for region in REGIONS
        ]
    ).set_index("region")
    comp.to_csv(ROOT / "2d_lcc_comparison.csv")

    mare = stats[["vol_signed_mean_pct", "vol_mare_pct"]].copy()
    mare["ecart"] = mare["vol_mare_pct"] - mare["vol_signed_mean_pct"].abs()
    mare["interpretation"] = mare["ecart"].apply(
        lambda x: "compensation d'erreurs" if x > 5 else "cohérent"
    )

    lines = [
        "# Analyse complémentaire 2D — Réponses aux 4 points",
        "",
        "_Prototype pédagogique — sans valeur diagnostique._",
        "",
        "## 1. Protocole",
        "",
        f"- Jeu de test : {n_test} patients, split par patient (aucun chevauchement).",
        "- Métriques 3D calculées sur les volumes reconstruits après empilement des coupes, jamais coupe par coupe.",
        "- Dice : GT vide + prédiction vide → 1 ; GT vide + prédiction non vide → 0.",
        "- HD95 : moyenne et médiane toutes deux rapportées.",
        "",
        "## 2. Statistiques par région (avant LCC)",
        "",
        "| Région | Dice moy ± std | Médiane | IQR [Q1 ; Q3] | HD95 méd. (mm) | n(Dice < 0.1) | n(GT vide) |",
        "|---|---|---|---|---|---|---|",
    ]
    for region in REGIONS:
        s = stats.loc[region]
        lines.append(
            f"| **{region}** | {s['dice_mean']:.3f} ± {s['dice_std']:.3f} | "
            f"{s['dice_median']:.3f} | [{s['dice_q1']:.3f} ; {s['dice_q3']:.3f}] | "
            f"{s['hd95_median']:.2f} | {int(s['n_dice_lt_0.1'])} | "
            f"{len(empty_et) if region == 'ET' else 0} |"
        )
    lines += [
        "",
        f"Patients sans zone rehaussée (ET) en vérité-terrain : **{len(empty_et)} / {n_test}** "
        f"(IDs : {', '.join(empty_et)}).",
        "",
        "## 3. Post-traitement LCC",
        "",
        "| Région | Dice avant | Dice après | Δ Dice | HD95 méd. avant | HD95 méd. après | Δ HD95 |",
        "|---|---|---|---|---|---|---|",
    ]
    for region in REGIONS:
        c = comp.loc[region]
        lines.append(
            f"| **{region}** | {c['dice_avant']:.4f} | {c['dice_apres']:.4f} | "
            f"{c['delta_dice']:+.4f} | {c['hd95_med_avant']:.2f} | "
            f"{c['hd95_med_apres']:.2f} | {c['delta_hd95']:+.2f} |"
        )
    lines += [
        "",
        "## 4. Erreur signée vs MARE",
        "",
        "| Région | Erreur signée (%) | MARE (%) | Écart | Interprétation |",
        "|---|---|---|---|---|",
    ]
    for region in REGIONS:
        m = mare.loc[region]
        lines.append(
            f"| **{region}** | {m['vol_signed_mean_pct']:+.2f} | {m['vol_mare_pct']:.2f} | "
            f"{m['ecart']:.2f} | {m['interpretation']} |"
        )
    lines.append("")
    (ROOT / "2d_complementaire.md").write_text("\n".join(lines), encoding="utf-8")

    print(stats[["dice_mean", "dice_median", "dice_q1", "dice_q3",
                 "hd95_mean", "hd95_median", "vol_mare_pct", "n_dice_lt_0.1"]]
          .round(4).to_string())
    print(f"\nPatients ET- : {len(empty_et)} / {n_test} : {empty_et}")
    print(comp.round(4).to_string())
    print("\nEcrits : 2d_stats_extended.csv, 2d_lcc_comparison.csv, "
          "2d_test_metrics_lcc.csv, 2d_complementaire.md, "
          "report/figures/2d_dice_boxplots.png")


if __name__ == "__main__":
    main()
