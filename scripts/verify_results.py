"""Recalcula las métricas de test desde las predicciones guardadas y las compara con la tabla de referencia.

No requiere GPU ni imágenes. Lee results/test_predictions_65.csv.gz (13 métodos x 5 semillas sobre los
25 250 ejemplos del test oficial), calcula accuracy y precisión/recall/F1 macro por corrida, y reporta
media y desviación muestral (ddof=1) por método.

Uso:
    python scripts/verify_results.py
Salida: results/metrics_recomputed.csv. Termina con error si algún valor difiere de
results/reference_summary_pct.csv en más de 1e-6 puntos porcentuales.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
N_CLASSES = 101

NAMES = {
    "resnet50_softmax": ("ResNet-50", "congelada", "softmax"),
    "resnet50_hinge2": ("ResNet-50", "congelada", "SVM lineal"),
    "resnet50_knn": ("ResNet-50", "congelada", "k-NN"),
    "resnet50_finetuned": ("ResNet-50", "ajuste fino", "softmax"),
    "dinov2_s_softmax": ("DINOv2-S", "congelada", "softmax"),
    "dinov2_s_hinge2": ("DINOv2-S", "congelada", "SVM lineal"),
    "dinov2_s_knn": ("DINOv2-S", "congelada", "k-NN"),
    "dinov3_s_softmax_matched": ("DINOv3-S", "congelada", "softmax"),
    "dinov3_s_hinge2_matched": ("DINOv3-S", "congelada", "SVM lineal"),
    "dinov3_s_knn_matched": ("DINOv3-S", "congelada", "k-NN"),
    "dinov3_b_softmax_matched": ("DINOv3-B", "congelada", "softmax"),
    "dinov3_b_hinge2_matched": ("DINOv3-B", "congelada", "SVM lineal"),
    "dinov3_b_knn_matched": ("DINOv3-B", "congelada", "k-NN"),
}


def macro_metrics(y_true, y_pred):
    cm = np.bincount(y_true * N_CLASSES + y_pred, minlength=N_CLASSES ** 2).reshape(N_CLASSES, N_CLASSES)
    tp = np.diag(cm).astype(float)
    pred_n, true_n = cm.sum(0), cm.sum(1)
    precision = np.divide(tp, pred_n, out=np.zeros(N_CLASSES), where=pred_n > 0)
    recall = np.divide(tp, true_n, out=np.zeros(N_CLASSES), where=true_n > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros(N_CLASSES), where=denom > 0)
    return tp.sum() / cm.sum(), precision.mean(), recall.mean(), f1.mean()


def main():
    df = pd.read_csv(ROOT / "results/test_predictions_65.csv.gz")
    y_true = df["y_true"].to_numpy()
    runs = []
    for column in df.columns[2:]:
        method, seed = column.split("__seed")
        acc, prec, rec, f1 = macro_metrics(y_true, df[column].to_numpy())
        runs.append(dict(method=method, seed=int(seed), acc=100 * acc, precision=100 * prec, recall=100 * rec, f1=100 * f1))
    runs = pd.DataFrame(runs)
    summary = runs.groupby("method").agg(
        n_seeds=("seed", "count"),
        acc_mean=("acc", "mean"), acc_std=("acc", "std"),
        precision_mean=("precision", "mean"), precision_std=("precision", "std"),
        recall_mean=("recall", "mean"), recall_std=("recall", "std"),
        f1_mean=("f1", "mean"), f1_std=("f1", "std"),
    ).reset_index()
    summary.insert(1, "modelo", summary.method.map(lambda m: NAMES[m][0]))
    summary.insert(2, "backbone", summary.method.map(lambda m: NAMES[m][1]))
    summary.insert(3, "cabeza", summary.method.map(lambda m: NAMES[m][2]))
    summary = summary.sort_values("acc_mean", ascending=False).reset_index(drop=True)
    summary.to_csv(ROOT / "results/metrics_recomputed.csv", index=False, float_format="%.4f")

    reference = pd.read_csv(ROOT / "results/reference_summary_pct.csv").set_index("model")
    worst = 0.0
    for _, row in summary.iterrows():
        ref = reference.loc[row.method]
        for mine, theirs in [("acc_mean", "acc_mean_pct"), ("acc_std", "acc_std_pct"),
                             ("f1_mean", "f1_mean_pct"), ("f1_std", "f1_std_pct")]:
            worst = max(worst, abs(row[mine] - ref[theirs]))
    print(summary[["modelo", "backbone", "cabeza", "n_seeds", "acc_mean", "acc_std", "f1_mean", "f1_std"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nMayor diferencia con la tabla de referencia: {worst:.2e} puntos porcentuales")
    if worst > 1e-6:
        sys.exit("ERROR: las métricas recalculadas no coinciden con la referencia.")
    print("OK: las métricas coinciden con la referencia.")


if __name__ == "__main__":
    main()
