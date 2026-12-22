"""Figura de accuracy en test de los 13 métodos, a partir de results/metrics_recomputed.csv.

Ejecutar antes scripts/verify_results.py. Salida: figures/accuracy_por_metodo.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
FAMILY_COLOR = {"ResNet-50": "#257de0", "DINOv2-S": "#f47230", "DINOv3-S": "#00b894", "DINOv3-B": "#00b894"}
LEGEND = [("ResNet-50", "#257de0"), ("DINOv2 (Small)", "#f47230"), ("DINOv3 (Small y Base)", "#00b894")]


def label(row):
    backbone = "ajustada" if row.backbone == "ajuste fino" else "congelada"
    return f"{row.modelo} {backbone} · {row.cabeza}"


def main():
    df = pd.read_csv(ROOT / "results/metrics_recomputed.csv").sort_values("acc_mean")
    fig, ax = plt.subplots(figsize=(8, 5.4), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    y = range(len(df))
    ax.barh(list(y), df.acc_mean, xerr=df.acc_std, height=0.62,
            color=[FAMILY_COLOR[m] for m in df.modelo], error_kw=dict(ecolor=INK, elinewidth=1, capsize=2))
    for yi, (_, row) in zip(y, df.iterrows()):
        ax.text(row.acc_mean + row.acc_std + 0.8, yi, f"{row.acc_mean:.2f}", va="center", ha="left", fontsize=9, color=INK)
    ax.set_yticks(list(y))
    ax.set_yticklabels([label(r) for _, r in df.iterrows()], fontsize=9, color=INK)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Accuracy en test (%)", color=MUTED, fontsize=9)
    ax.tick_params(axis="x", colors=MUTED, labelsize=8)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c in LEGEND]
    ax.legend(handles, [n for n, _ in LEGEND], loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3,
              frameon=False, fontsize=9, labelcolor=INK, borderaxespad=0.3)
    fig.suptitle("Accuracy en test por método, Food-101 (media de 5 semillas)", x=0.02, ha="left", fontsize=12, color=INK)
    fig.text(0.02, 0.01, "Test oficial (25 250 imágenes) compartido entre semillas. Barras de error: ±1 desviación muestral "
             "(≤ 0,15 puntos; apenas visibles).", fontsize=7.5, color=MUTED, ha="left")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    out = ROOT / "figures/accuracy_por_metodo.png"
    fig.savefig(out, dpi=200)
    print("Guardado:", out)


if __name__ == "__main__":
    main()
