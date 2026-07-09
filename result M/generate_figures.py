"""
Generate publication-style figures from CSVs in this folder.

Data limits (honest):
- No per-sample scores -> ROC *curves* are not identifiable; we plot (FPR,TPR)
  at the reported operating threshold and annotate ROC-AUC from the same tables.
- No trained models / SHAP / gain -> no feature-importance figure from these files.
"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "figures")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "legend.fontsize": 8,
        "font.family": "sans-serif",
    }
)


def load_table3() -> pd.DataFrame:
    return pd.read_csv(os.path.join(BASE, "table3_internal_comparison.csv"))


def load_external() -> pd.DataFrame:
    return pd.read_csv(os.path.join(BASE, "external_test_results.csv"))


def add_roc_point_axes(ax, title: str, subtitle: str | None = None) -> None:
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.45, label="Chance")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("False positive rate (1 − specificity)")
    ax.set_ylabel("True positive rate (recall)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.25)
    ax.set_title(title)
    if subtitle:
        ax.text(0.5, -0.18, subtitle, transform=ax.transAxes, ha="center", fontsize=8, color="0.35")


def fig_internal_operating_points() -> None:
    t3 = load_table3()
    t3 = t3.copy()
    t3["TPR"] = t3["recall_sensitivity"]
    t3["FPR"] = 1.0 - t3["specificity"]

    pick = []
    classical = {"RandomForest", "SVM", "GradientBoosting", "XGBoost"}
    for m in classical:
        row = t3[(t3["model"] == m) & (t3["operating_point"] == "standard")]
        pick.append(row.iloc[0])
    for m in ("ML_VotingEnsemble", "StackingEnsemble"):
        row = t3[(t3["model"] == m) & (t3["operating_point"] == "standard")]
        pick.append(row.iloc[0])
    for m in ("CNN", "BiLSTM"):
        row = t3[(t3["model"] == m) & (t3["operating_point"].str.contains("baseline", case=False))]
        pick.append(row.iloc[0])
    row = t3[(t3["model"] == "Hybrid_XGB") & (t3["operating_point"] == "standard")]
    pick.append(row.iloc[0])

    df = pd.DataFrame(pick)

    colors = {
        "RandomForest": "#4e79a7",
        "SVM": "#a0cbe8",
        "GradientBoosting": "#f28e2b",
        "XGBoost": "#ff9da7",
        "ML_VotingEnsemble": "#59a14f",
        "StackingEnsemble": "#8cd17d",
        "CNN": "#b6992d",
        "BiLSTM": "#e15759",
        "Hybrid_XGB": "#6f4e9b",
    }

    fig, ax = plt.subplots(figsize=(7, 6.2))
    add_roc_point_axes(
        ax,
        "Internal validation — models at reported operating points",
        "ROC-AUC is from the same evaluation; points are (FPR, TPR) at that threshold, not full ROC curves.",
    )

    for _, r in df.iterrows():
        m = r["model"]
        ax.scatter(
            r["FPR"],
            r["TPR"],
            s=70,
            c=colors.get(m, "#333333"),
            edgecolors="white",
            linewidths=0.6,
            zorder=3,
            label=f"{m} (AUC={r['roc_auc']:.3f})",
        )

    ax.legend(loc="lower right", framealpha=0.92, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "internal_models_roc_space.png"), bbox_inches="tight")
    plt.close(fig)


def fig_category_bars() -> None:
    t3 = load_table3()
    classical = t3[t3["model"].isin(["RandomForest", "SVM", "GradientBoosting", "XGBoost"])]
    classical = classical[classical["operating_point"] == "standard"]
    ens = t3[t3["model"].isin(["ML_VotingEnsemble", "StackingEnsemble"])]
    ens = ens[ens["operating_point"] == "standard"]
    dl = t3[t3["model"].isin(["CNN", "BiLSTM"])]
    dl = dl[dl["operating_point"].str.contains("baseline", case=False)]
    hy = t3[(t3["model"] == "Hybrid_XGB") & (t3["operating_point"] == "standard")]

    cats = ["Classical ML", "Ensembles", "DL-only", "HybridXGB"]
    vals = [
        classical["roc_auc"].max(),
        ens["roc_auc"].max(),
        dl["roc_auc"].max(),
        float(hy["roc_auc"].iloc[0]),
    ]
    colors = ["#4e79a7", "#59a14f", "#e15759", "#6f4e9b"]

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    x = np.arange(len(cats))
    bars = ax.bar(x, vals, color=colors, edgecolor="white", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=0)
    ax.set_ylabel("ROC-AUC (internal)")
    ax.set_ylim(0, 1.05)
    ax.axhline(1.0, color="0.85", lw=1, zorder=0)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=10)
    ax.set_title("ROC-AUC by model category (internal validation)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "bar_roc_auc_by_category.png"), bbox_inches="tight")
    plt.close(fig)


def fig_external_two_models() -> None:
    ext = load_external()
    sub = ext[ext["subset"] == "External-All"]
    rows = sub[sub["model"].isin(["Hybrid_XGB", "StackingEnsemble"])]

    fig, ax = plt.subplots(figsize=(6.5, 5.8))
    n = int(rows["n_total"].iloc[0])
    add_roc_point_axes(
        ax,
        f"External validation (n={n}) — HybridXGB vs Stacking",
        "Single operating point per model; ROC-AUC shown in legend.",
    )

    palette = {"Hybrid_XGB": "#6f4e9b", "StackingEnsemble": "#59a14f"}
    for _, r in rows.iterrows():
        tpr = r["recall_sensitivity"]
        fpr = 1.0 - r["specificity"]
        label = f"{r['model'].replace('_', ' ')}  AUC={r['roc_auc']:.4f}"
        ax.scatter(
            fpr,
            tpr,
            s=120,
            c=palette.get(r["model"], "#333"),
            edgecolors="white",
            linewidths=0.8,
            zorder=4,
            label=label,
        )
    ax.legend(loc="lower right", framealpha=0.95)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "external_hybrid_vs_stacking_roc_space.png"), bbox_inches="tight")
    plt.close(fig)


def fig_confusion_hybrid_external() -> None:
    ext = load_external()
    row = ext[(ext["model"] == "Hybrid_XGB") & (ext["subset"] == "External-All")].iloc[0]
    tn, fp, fn, tp = int(row["tn"]), int(row["fp"]), int(row["fn"]), int(row["tp"])
    cm = np.array([[tn, fp], [fn, tp]], dtype=float)

    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(cm, cmap="Blues", vmin=0)

    labels = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{labels[i][j]}\n{int(cm[i, j])}", ha="center", va="center", fontsize=12, color="0.1")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred benign", "Pred pathogenic"])
    ax.set_yticklabels(["Actual benign", "Actual pathogenic"])
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    ax.set_title(f"HybridXGB — External-All (n={int(row['n_total'])})\nRecall (pathogenic): {recall:.4f} — 0 false negatives")
    for i in range(2):
        for j in range(2):
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="0.4", lw=1.2))

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "confusion_hybrid_xgb_external_all.png"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    print("Feature importance: NO — no feature names / importances / model artifacts in this folder.")
    fig_internal_operating_points()
    fig_category_bars()
    fig_external_two_models()
    fig_confusion_hybrid_external()
    print(f"Wrote figures under: {OUT}")


if __name__ == "__main__":
    main()
