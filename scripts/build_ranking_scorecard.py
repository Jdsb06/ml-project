"""Build a print-sized ranking comparison from the published Analysis B CSV."""

from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis_common import DPI, plt, registry

BASE_NAMES = {
    "decision_tree": "Decision Tree", "random_forest": "Random Forest", "adaboost": "AdaBoost",
    "gradient_boosting": "Gradient Boosting", "xgboost": "XGBoost", "lightgbm": "LightGBM",
    "catboost": "CatBoost", "pca_logistic": "PCA + Logistic", "pca_random_forest": "PCA + Random Forest",
    "logistic_baseline": "Logistic Regression", "pca_comparator": "PCA + CatBoost",
}
VARIANTS = {"calibration_reference": "reference", "sigmoid": "sigmoid", "isotonic": "isotonic"}


def label(model_id):
    base, _, variant = model_id.partition("__")
    return f"{BASE_NAMES[base]} · {VARIANTS[variant]}" if variant else BASE_NAMES[base]


def main():
    metrics = pd.read_csv(ROOT / "results/checkpoint5/analysis_B/prediction_metrics.csv").set_index("model_id")
    entries = registry()["models"]
    assert set(metrics.index) == {entry["model_id"] for entry in entries}
    groups = [
        ("Full-training fits", sorted((key for key in metrics.index if "__" not in key),
                                      key=lambda key: metrics.at[key, "roc_auc"], reverse=True)),
        ("Matched calibration fits", sorted((key for key in metrics.index if "__" in key),
                                            key=lambda key: (key.split("__")[0], key.split("__")[1]))),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 6.5), sharey=True,
                             gridspec_kw={"wspace": 0.12})
    positions, names = [], []
    row = 0
    for caption, keys in groups:
        positions.append(row)
        names.append(caption)
        row += 1
        for index, key in enumerate(keys):
            positions.append(row)
            names.append(label(key))
            selected = key == "lightgbm__sigmoid"
            for ax, metric in zip(axes, ("roc_auc", "pr_auc"), strict=True):
                value = metrics.at[key, metric]
                color = "#9a3a2b" if selected else "#126962"
                ax.axhspan(row - 0.43, row + 0.43, color="#f1f5f7" if index % 2 == 0 else "white", zorder=-1)
                ax.scatter(value, row, s=21, color=color, zorder=3)
                ax.annotate(f"{value:.4f}", (value, row), xytext=(6, 0), textcoords="offset points",
                            va="center", color=color, fontsize=9, fontweight="bold" if selected else "normal")
            row += 1
        row += 0.45
    for ax, title, limits, ticks in zip(
        axes, ("ROC-AUC", "Average precision"), ((0.665, 0.745), (0.307, 0.435)),
        ((0.67, 0.69, 0.71, 0.73), (0.32, 0.35, 0.38, 0.41)), strict=True,
    ):
        ax.set(xlim=limits, xticks=ticks, ylim=(row - 0.5, -0.6))
        ax.set_title(title, loc="left", fontweight="bold", fontsize=12)
        ax.grid(axis="x", color="#dbe2e5", linewidth=0.75)
        ax.tick_params(axis="both", length=0, labelsize=9)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_yticks(positions, names)
    axes[1].tick_params(labelleft=False)
    for text in axes[0].get_yticklabels():
        if text.get_text() in {"Full-training fits", "Matched calibration fits"}:
            text.set_weight("bold")
        if text.get_text() == "LightGBM · sigmoid":
            text.set_color("#9a3a2b")
            text.set_weight("bold")
    fig.subplots_adjust(left=0.29, right=0.98, top=0.89, bottom=0.08)
    fig.suptitle("Held-out ranking across all 20 artifacts", x=0.29, y=0.98, ha="left", fontsize=15, weight="bold")
    fig.text(0.29, 0.932, "2017–2018 resolved loans · accent marks the app default", ha="left", fontsize=10)
    fig.savefig(ROOT / "figures/analysis_B/ranking_scorecard.png", dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
