"""Figure de boîtes à moustaches Dice et HD95 par région (2D vs 3D).

Source : les deux CSV de métriques du jeu de test (23 patients).
Sortie : report/figures/boxplots_dice_hd95.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "local_data" / "NeuroNav3D" / "04_RESULTS"
OUT = ROOT / "report" / "figures" / "boxplots_dice_hd95.png"
REGIONS = ("WT", "TC", "ET", "ED")


def main() -> None:
    data = {
        "2D": pd.read_csv(RESULTS / "2d_test_metrics.csv"),
        "3D": pd.read_csv(RESULTS / "3d_test_metrics.csv"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    colors = {"2D": "#4C78A8", "3D": "#E45756"}

    for ax, column, title in zip(
        axes, ("dice", "hd95_mm"), ("Dice par région", "HD95 par région (mm)")
    ):
        for i, region in enumerate(REGIONS):
            series = [
                df.loc[df["region"] == region, column].dropna().to_numpy()
                for df in data.values()
            ]
            bp = ax.boxplot(
                series,
                positions=[i - 0.19, i + 0.19],
                widths=0.34,
                patch_artist=True,
            )
            for box, name in zip(bp["boxes"], data):
                box.set_facecolor(colors[name])
                box.set_alpha(0.75)
            for key in ("whiskers", "caps", "medians", "fliers"):
                for item in bp[key]:
                    item.set(color="#333333", linewidth=1.1)
        ax.set_xticks(range(len(REGIONS)))
        ax.set_xticklabels(REGIONS)
        ax.set_title(title)
        ax.set_xlabel("Région")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(
            [plt.Rectangle((0, 0), 1, 1, fc=colors[n], alpha=0.75) for n in data],
            list(data),
            loc="upper right",
            frameon=False,
        )

    axes[0].set_ylabel("Dice (0–1)")
    axes[1].set_ylabel("HD95 (mm)")
    fig.suptitle(
        "Distribution sur les 23 patients du test (médiane = trait horizontal)",
        fontsize=11,
    )
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=180)
    print(f"Écrit : {OUT}")


if __name__ == "__main__":
    main()
