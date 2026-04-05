"""
XGBoost-Based Detection of Fake Instagram Accounts
====================================================
train.py — Model training, evaluation, and persistence.
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, precision_recall_curve, average_precision_score
)
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
from xgboost import plot_importance

from config import PATHS, MODEL_PARAMS, TRAIN_CONFIG, FEATURES
from utils import load_data, preprocess, get_logger

logger = get_logger(__name__)


# ─── Data ────────────────────────────────────────────────────────────────────

def load_and_prepare():
    """Load CSV, run preprocessing, return X, y."""
    df = load_data(PATHS["data"])
    df = preprocess(df)

    X = df[FEATURES]
    y = df["fake"]

    logger.info(f"Dataset: {len(df)} rows | Real: {(y==0).sum()} | Fake: {(y==1).sum()}")
    return X, y


# ─── Training ─────────────────────────────────────────────────────────────────

def train_model(X_train, y_train):
    """Train XGBoost classifier with early stopping on validation split."""
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train,
        test_size=TRAIN_CONFIG["val_size"],
        stratify=y_train,
        random_state=TRAIN_CONFIG["random_state"]
    )

    scale_pos_weight = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
    logger.info(f"scale_pos_weight = {scale_pos_weight:.3f}")

    params = {**MODEL_PARAMS, "scale_pos_weight": scale_pos_weight}
    model = xgb.XGBClassifier(**params)

    model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        verbose=False
    )

    logger.info(f"Best iteration: {model.best_iteration}")
    return model


# ─── Evaluation ───────────────────────────────────────────────────────────────

def evaluate(model, X_test, y_test):
    """Full evaluation suite — returns dict of metrics."""
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    report  = classification_report(y_test, y_pred, output_dict=True)
    auc     = roc_auc_score(y_test, y_proba)
    ap      = average_precision_score(y_test, y_proba)
    cm      = confusion_matrix(y_test, y_pred)

    logger.info(f"\n{classification_report(y_test, y_pred)}")
    logger.info(f"ROC-AUC  : {auc:.4f}")
    logger.info(f"Avg Prec : {ap:.4f}")

    return {
        "report": report,
        "roc_auc": auc,
        "avg_precision": ap,
        "confusion_matrix": cm.tolist(),
        "y_test": y_test.tolist(),
        "y_proba": y_proba.tolist(),
        "y_pred": y_pred.tolist()
    }


# ─── Plots ────────────────────────────────────────────────────────────────────

MAROON  = "#6B0F1A"
CRIMSON = "#C41E3A"
ROSE    = "#FF6B8A"
CREAM   = "#F5E6D3"
DARK    = "#1A0A0E"
WINE    = "#8B1A2B"

def _style():
    plt.rcParams.update({
        "figure.facecolor":  DARK,
        "axes.facecolor":    "#120508",
        "axes.edgecolor":    WINE,
        "axes.labelcolor":   CREAM,
        "xtick.color":       CREAM,
        "ytick.color":       CREAM,
        "text.color":        CREAM,
        "grid.color":        "#3A1020",
        "grid.linestyle":    "--",
        "font.family":       "monospace",
    })


def plot_confusion_matrix(cm, out_dir):
    _style()
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="RdPu",
        linewidths=1, linecolor=DARK,
        xticklabels=["Real", "Fake"],
        yticklabels=["Real", "Fake"],
        ax=ax
    )
    ax.set_title("Confusion Matrix", color=CREAM, fontsize=14, pad=12)
    ax.set_xlabel("Predicted", labelpad=8)
    ax.set_ylabel("Actual",    labelpad=8)
    fig.tight_layout()
    path = os.path.join(out_dir, "confusion_matrix.png")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=DARK)
    plt.close()
    logger.info(f"Saved → {path}")


def plot_roc_pr(metrics, out_dir):
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    y_test  = np.array(metrics["y_test"])
    y_proba = np.array(metrics["y_proba"])

    # ROC
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    ax = axes[0]
    ax.plot(fpr, tpr, color=CRIMSON, lw=2, label=f"AUC = {metrics['roc_auc']:.3f}")
    ax.plot([0,1],[0,1], color=WINE, lw=1, linestyle="--", alpha=0.6)
    ax.fill_between(fpr, tpr, alpha=0.12, color=CRIMSON)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve", color=CREAM, fontsize=13)
    ax.legend(facecolor=DARK, edgecolor=WINE)
    ax.grid(True, alpha=0.3)

    # PR
    prec, rec, _ = precision_recall_curve(y_test, y_proba)
    ax = axes[1]
    ax.plot(rec, prec, color=ROSE, lw=2, label=f"AP = {metrics['avg_precision']:.3f}")
    ax.fill_between(rec, prec, alpha=0.12, color=ROSE)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve", color=CREAM, fontsize=13)
    ax.legend(facecolor=DARK, edgecolor=WINE)
    ax.grid(True, alpha=0.3)

    fig.suptitle("Model Performance", color=CREAM, fontsize=15, y=1.02)
    fig.tight_layout()
    path = os.path.join(out_dir, "roc_pr_curves.png")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=DARK)
    plt.close()
    logger.info(f"Saved → {path}")


def plot_feature_importance(model, out_dir):
    _style()
    fig, ax = plt.subplots(figsize=(8, 6))
    plot_importance(
        model, ax=ax,
        importance_type="gain",
        color=CRIMSON,
        edgecolor=MAROON,
        max_num_features=12,
        title="Feature Importance (Gain)"
    )
    ax.set_title("Feature Importance (Gain)", color=CREAM, fontsize=13)
    fig.tight_layout()
    path = os.path.join(out_dir, "feature_importance.png")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=DARK)
    plt.close()
    logger.info(f"Saved → {path}")


def plot_score_distribution(metrics, out_dir):
    _style()
    y_test  = np.array(metrics["y_test"])
    y_proba = np.array(metrics["y_proba"])

    fig, ax = plt.subplots(figsize=(8, 5))
    bins = np.linspace(0, 1, 40)
    ax.hist(y_proba[y_test == 0], bins=bins, alpha=0.75,
            color=ROSE,    label="Real",  edgecolor=DARK, linewidth=0.5)
    ax.hist(y_proba[y_test == 1], bins=bins, alpha=0.75,
            color=CRIMSON, label="Fake",  edgecolor=DARK, linewidth=0.5)
    ax.axvline(0.5, color=CREAM, linestyle="--", lw=1.2, alpha=0.7, label="Threshold 0.5")
    ax.set_xlabel("Predicted Probability (Fake)")
    ax.set_ylabel("Count")
    ax.set_title("Score Distribution", color=CREAM, fontsize=13)
    ax.legend(facecolor=DARK, edgecolor=WINE)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = os.path.join(out_dir, "score_distribution.png")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=DARK)
    plt.close()
    logger.info(f"Saved → {path}")


# ─── Cross-validation ─────────────────────────────────────────────────────────

def cross_validate(X, y):
    """5-fold stratified CV — log mean ± std AUC."""
    # Remove early stopping for CV since no eval_set is provided
    cv_params = {k: v for k, v in MODEL_PARAMS.items() if k != "early_stopping_rounds"}
    model = xgb.XGBClassifier(**cv_params)
    cv    = StratifiedKFold(n_splits=5, shuffle=True,
                            random_state=TRAIN_CONFIG["random_state"])
    scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
    logger.info(f"CV ROC-AUC: {scores.mean():.4f} ± {scores.std():.4f}")
    return scores


# ─── Persistence ──────────────────────────────────────────────────────────────

def save_model(model, scaler, out_dir):
    model_path  = os.path.join(out_dir, "xgb_model.pkl")
    scaler_path = os.path.join(out_dir, "scaler.pkl")
    with open(model_path,  "wb") as f: pickle.dump(model,  f)
    with open(scaler_path, "wb") as f: pickle.dump(scaler, f)
    logger.info(f"Model  saved → {model_path}")
    logger.info(f"Scaler saved → {scaler_path}")


def save_metrics(metrics, out_dir):
    path = os.path.join(out_dir, "metrics.json")
    export = {k: v for k, v in metrics.items()
              if k not in ("y_test", "y_proba", "y_pred")}
    with open(path, "w") as f:
        json.dump(export, f, indent=2)
    logger.info(f"Metrics saved → {path}")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(PATHS["models"],  exist_ok=True)
    os.makedirs(PATHS["outputs"], exist_ok=True)

    logger.info("=" * 60)
    logger.info("XGBoost — Fake Instagram Account Detector")
    logger.info("=" * 60)

    # 1. Load
    X, y = load_and_prepare()

    # 2. Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TRAIN_CONFIG["test_size"],
        stratify=y,
        random_state=TRAIN_CONFIG["random_state"]
    )

    # 3. Scale
    scaler  = StandardScaler()
    X_train = pd.DataFrame(scaler.fit_transform(X_train), columns=FEATURES)
    X_test  = pd.DataFrame(scaler.transform(X_test),      columns=FEATURES)

    # 4. Cross-validate
    logger.info("\n── Cross-Validation ──")
    cross_validate(X_train, y_train)

    # 5. Train
    logger.info("\n── Training ──")
    model = train_model(X_train, y_train)

    # 6. Evaluate
    logger.info("\n── Evaluation ──")
    metrics = evaluate(model, X_test, y_test)
    save_metrics(metrics, PATHS["outputs"])

    # 7. Plots
    logger.info("\n── Generating Plots ──")
    cm = np.array(metrics["confusion_matrix"])
    plot_confusion_matrix(cm,       PATHS["outputs"])
    plot_roc_pr(metrics,            PATHS["outputs"])
    plot_feature_importance(model,  PATHS["outputs"])
    plot_score_distribution(metrics,PATHS["outputs"])

    # 8. Save
    logger.info("\n── Saving Model ──")
    save_model(model, scaler, PATHS["models"])

    logger.info("\n✓ Pipeline complete.")


if __name__ == "__main__":
    main()
