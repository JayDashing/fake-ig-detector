"""
eda.py — Exploratory Data Analysis for the Instagram dataset.

Run:
    python src/eda.py

Outputs PNG plots to outputs/.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import PATHS, FEATURES, FEATURE_DISPLAY
from utils import load_data, preprocess, get_logger

logger = get_logger(__name__)

# ─── Color palette ────────────────────────────────────────────────────────────
DARK    = "#1A0A0E"
MAROON  = "#6B0F1A"
CRIMSON = "#C41E3A"
ROSE    = "#FF6B8A"
WINE    = "#8B1A2B"
CREAM   = "#F5E6D3"
SAND    = "#D4A080"


def _style():
    plt.rcParams.update({
        "figure.facecolor": DARK,
        "axes.facecolor":   "#120508",
        "axes.edgecolor":   WINE,
        "axes.labelcolor":  CREAM,
        "xtick.color":      CREAM,
        "ytick.color":      CREAM,
        "text.color":       CREAM,
        "grid.color":       "#3A1020",
        "grid.linestyle":   "--",
        "font.family":      "monospace",
    })


# ─── Plot 1: Class distribution ───────────────────────────────────────────────

def plot_class_balance(df, out_dir):
    _style()
    counts = df["fake"].value_counts().sort_index()
    labels = ["Real", "Fake"]
    colors = [ROSE, CRIMSON]

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    # Bar
    axes[0].bar(labels, counts.values, color=colors,
                edgecolor=DARK, linewidth=1.2, width=0.5)
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + 20, str(v), ha="center", color=CREAM, fontsize=12)
    axes[0].set_title("Class Distribution", color=CREAM, fontsize=13)
    axes[0].set_ylabel("Count")
    axes[0].grid(True, axis="y", alpha=0.3)

    # Pie
    axes[1].pie(
        counts.values, labels=labels,
        colors=colors, autopct="%1.1f%%",
        startangle=140, pctdistance=0.75,
        textprops={"color": CREAM, "fontsize": 11},
        wedgeprops={"edgecolor": DARK, "linewidth": 1.5}
    )
    axes[1].set_title("Class Ratio", color=CREAM, fontsize=13)

    fig.suptitle("Label Balance", color=CREAM, fontsize=15, y=1.01)
    fig.tight_layout()
    path = os.path.join(out_dir, "eda_class_balance.png")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=DARK)
    plt.close()
    logger.info(f"Saved → {path}")


# ─── Plot 2: Feature distributions Real vs Fake ───────────────────────────────

def plot_feature_distributions(df, out_dir):
    _style()
    n_cols = 3
    n_rows = (len(FEATURES) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, n_rows * 3.5))
    axes = axes.flatten()

    real = df[df["fake"] == 0]
    fake = df[df["fake"] == 1]

    for i, feat in enumerate(FEATURES):
        ax   = axes[i]
        data = df[feat].clip(upper=df[feat].quantile(0.99))  # remove extreme outliers for viz

        ax.hist(real[feat].clip(upper=data.max()), bins=30,
                alpha=0.65, color=ROSE,    label="Real", edgecolor=DARK, linewidth=0.3)
        ax.hist(fake[feat].clip(upper=data.max()), bins=30,
                alpha=0.65, color=CRIMSON, label="Fake", edgecolor=DARK, linewidth=0.3)
        ax.set_title(FEATURE_DISPLAY.get(feat, feat), color=CREAM, fontsize=9.5, pad=5)
        ax.tick_params(labelsize=8)
        ax.grid(True, alpha=0.25)
        if i == 0:
            ax.legend(fontsize=8, facecolor=DARK, edgecolor=WINE)

    # Hide empty subplots
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Feature Distributions: Real vs. Fake", color=CREAM, fontsize=14, y=1.01)
    fig.tight_layout()
    path = os.path.join(out_dir, "eda_feature_distributions.png")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=DARK)
    plt.close()
    logger.info(f"Saved → {path}")


# ─── Plot 3: Correlation heatmap ──────────────────────────────────────────────

def plot_correlation(df, out_dir):
    _style()
    corr = df[FEATURES + ["fake"]].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))

    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f",
        cmap=sns.diverging_palette(10, 230, as_cmap=True),
        center=0, linewidths=0.4, linecolor=DARK,
        ax=ax, cbar_kws={"shrink": 0.8}
    )
    ax.set_title("Feature Correlation Matrix", color=CREAM, fontsize=13, pad=12)
    ax.tick_params(axis="x", rotation=40, labelsize=8)
    ax.tick_params(axis="y", rotation=0,  labelsize=8)
    labels_x = [FEATURE_DISPLAY.get(t.get_text(), t.get_text()) for t in ax.get_xticklabels()]
    labels_y = [FEATURE_DISPLAY.get(t.get_text(), t.get_text()) for t in ax.get_yticklabels()]
    ax.set_xticklabels(labels_x, rotation=35, ha="right")
    ax.set_yticklabels(labels_y)

    fig.tight_layout()
    path = os.path.join(out_dir, "eda_correlation.png")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=DARK)
    plt.close()
    logger.info(f"Saved → {path}")


# ─── Plot 4: Key feature box plots ────────────────────────────────────────────

def plot_key_boxplots(df, out_dir):
    _style()
    key_feats = ["#followers", "#follows", "#posts",
                 "followers_following_ratio", "description length"]
    fig, axes = plt.subplots(1, len(key_feats), figsize=(16, 5))

    palette = {0: ROSE, 1: CRIMSON}

    for ax, feat in zip(axes, key_feats):
        clipped = df[feat].clip(upper=df[feat].quantile(0.95))
        tmp = df.copy()
        tmp[feat] = clipped

        bp = ax.boxplot(
            [tmp[tmp["fake"] == 0][feat].values,
             tmp[tmp["fake"] == 1][feat].values],
            patch_artist=True,
            medianprops={"color": CREAM, "linewidth": 2},
            whiskerprops={"color": SAND},
            capprops={"color": SAND},
            flierprops={"marker": ".", "color": SAND, "alpha": 0.3, "markersize": 3}
        )
        bp["boxes"][0].set_facecolor(ROSE)
        bp["boxes"][0].set_alpha(0.7)
        bp["boxes"][1].set_facecolor(CRIMSON)
        bp["boxes"][1].set_alpha(0.7)

        ax.set_xticklabels(["Real", "Fake"])
        ax.set_title(FEATURE_DISPLAY.get(feat, feat), color=CREAM, fontsize=9.5)
        ax.grid(True, alpha=0.25, axis="y")

    fig.suptitle("Key Feature Distributions (95th-pct clipped)", color=CREAM, fontsize=13)
    fig.tight_layout()
    path = os.path.join(out_dir, "eda_boxplots.png")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=DARK)
    plt.close()
    logger.info(f"Saved → {path}")


# ─── Plot 5: Pairplot (subset of features) ───────────────────────────────────

def plot_pairplot(df, out_dir):
    """Lightweight pairplot on 4 most discriminative features."""
    _style()
    subset_feats = ["#followers", "#follows", "description length",
                    "followers_following_ratio", "fake"]
    sub = df[subset_feats].copy()
    sub["#followers"]             = sub["#followers"].clip(upper=sub["#followers"].quantile(0.95))
    sub["followers_following_ratio"] = sub["followers_following_ratio"].clip(upper=50)

    g = sns.pairplot(
        sub, hue="fake",
        palette={0: ROSE, 1: CRIMSON},
        plot_kws={"alpha": 0.4, "s": 12, "edgecolor": "none"},
        diag_kind="kde",
        diag_kws={"alpha": 0.6, "fill": True}
    )
    g.fig.suptitle("Pairplot — Key Features", color=CREAM, y=1.01, fontsize=13)
    g.fig.patch.set_facecolor(DARK)
    for ax in g.axes.flatten():
        ax.set_facecolor("#120508")
        ax.tick_params(colors=CREAM, labelsize=7)
        ax.xaxis.label.set_color(CREAM)
        ax.yaxis.label.set_color(CREAM)
        for spine in ax.spines.values():
            spine.set_edgecolor(WINE)

    path = os.path.join(out_dir, "eda_pairplot.png")
    g.fig.savefig(path, dpi=120, bbox_inches="tight", facecolor=DARK)
    plt.close()
    logger.info(f"Saved → {path}")


# ─── Summary stats ────────────────────────────────────────────────────────────

def print_summary(df):
    print("\n" + "═" * 60)
    print("  Dataset Summary")
    print("═" * 60)
    print(f"  Total rows  : {len(df)}")
    print(f"  Real (0)    : {(df['fake']==0).sum()}")
    print(f"  Fake (1)    : {(df['fake']==1).sum()}")
    print(f"  Features    : {len(FEATURES)}")
    print(f"  NaN values  : {df[FEATURES].isna().sum().sum()}")
    print("\n  Numeric summary (first 5 features):")
    print(df[FEATURES[:5]].describe().round(3).to_string())
    print("═" * 60 + "\n")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(PATHS["outputs"], exist_ok=True)
    df = load_data(PATHS["data"])
    df = preprocess(df)

    print_summary(df)

    logger.info("Generating EDA plots…")
    plot_class_balance(df, PATHS["outputs"])
    plot_feature_distributions(df, PATHS["outputs"])
    plot_correlation(df, PATHS["outputs"])
    plot_key_boxplots(df, PATHS["outputs"])
    plot_pairplot(df, PATHS["outputs"])
    logger.info("EDA complete — all plots saved to outputs/")


if __name__ == "__main__":
    main()
