"""Train a temperature-scaled 30 -> 20 (ReLU) -> 2 Adam neural network.

Mirrors the architecture and train/test split from BreastCancerDLipynb.ipynb:
  - Target mapping: M (Malignant) -> 0, B (Benign) -> 1
  - Split: 80% train / 20% test, random_state=2
  - Preprocessing: StandardScaler fitted on X_train
  - Architecture: Input(30) -> Dense(20, ReLU) -> Output(2) with Adam optimizer
  - Calibration: Single-parameter Temperature Scaling (softmax(logits / T))
    learned via 5-fold out-of-fold cross-entropy minimization using SciPy
    (exact equivalent of the PyTorch LBFGS snippet, without requiring PyTorch).
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "breast-cancer.csv"
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "breast_cancer_model.joblib"
META_PATH = MODEL_DIR / "model_meta.json"

GROUP_LABELS = {
    "mean": "Mean",
    "se": "Standard Error",
    "worst": "Worst (Largest)",
}

FEATURE_DESCRIPTIONS = {
    "radius": "Distance from center to perimeter points",
    "texture": "Standard deviation of gray-scale values",
    "perimeter": "Perimeter length of the cell nucleus",
    "area": "Cross-sectional area of the cell nucleus",
    "smoothness": "Local variation in radius lengths",
    "compactness": "Perimeter² / Area − 1.0",
    "concavity": "Severity of concave contour portions",
    "concave points": "Number of concave contour portions",
    "symmetry": "Symmetry of the cell nucleus",
    "fractal dimension": "Coastline approximation − 1",
}


def compute_logits(model: MLPClassifier, X_scaled: np.ndarray) -> np.ndarray:
    """Recover log-probability logits (unique up to an additive constant)."""
    probs = np.clip(model.predict_proba(X_scaled), 1e-12, 1.0 - 1e-12)
    return np.log(probs)


def predict_calibrated_proba(
    model: MLPClassifier, X_scaled: np.ndarray, temperature: float
) -> np.ndarray:
    logits = compute_logits(model, X_scaled)
    return softmax(logits / temperature, axis=1)


def format_feature_meta(df: pd.DataFrame, feature_names: list[str], y: pd.Series) -> list[dict]:
    meta = []
    for idx, col in enumerate(feature_names):
        if col.endswith("_mean"):
            base, group = col[: -len("_mean")], "mean"
        elif col.endswith("_se"):
            base, group = col[: -len("_se")], "se"
        elif col.endswith("_worst"):
            base, group = col[: -len("_worst")], "worst"
        else:
            base, group = col, "mean"

        pretty_base = base.replace("_", " ").title()
        pretty_group = GROUP_LABELS[group]
        if group == "mean":
            label = f"Mean {pretty_base}"
        elif group == "se":
            label = f"{pretty_base} Error"
        else:
            label = f"Worst {pretty_base}"

        series = df[col]
        col_min = float(series.min())
        col_max = float(series.max())
        col_mean = float(series.mean())
        col_std = float(series.std(ddof=0)) or 1.0
        col_median = float(series.median())

        span = col_max - col_min
        if span >= 100:
            step = 1.0
            decimals = 2
        elif span >= 10:
            step = 0.1
            decimals = 3
        elif span >= 1:
            step = 0.01
            decimals = 4
        elif span >= 0.1:
            step = 0.001
            decimals = 5
        else:
            step = 0.0001
            decimals = 6

        meta.append(
            {
                "index": idx,
                "name": col,
                "label": label,
                "group": group,
                "group_label": pretty_group,
                "description": FEATURE_DESCRIPTIONS.get(base, ""),
                "min": round(col_min, 6),
                "max": round(col_max, 6),
                "mean": round(col_mean, 6),
                "median": round(col_median, 6),
                "std": round(col_std, 6),
                "mean_malignant": round(float(series[y == 0].mean()), 6),
                "mean_benign": round(float(series[y == 1].mean()), 6),
                "step": step,
                "decimals": decimals,
            }
        )
    return meta


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

    feature_names = [c for c in df.columns if c not in ("id", "diagnosis")]
    X = df[feature_names].astype(float)
    y = df["diagnosis"].map({"M": 0, "B": 1}).astype(int)

    if y.isna().any():
        raise ValueError("Unexpected diagnosis labels found; expected only 'M' and 'B'.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=2
    )
    X_tr_vals = X_train.values
    y_tr_vals = y_train.values
    X_te_vals = X_test.values
    y_te_vals = y_test.values

    # 1. Learn temperature T on 5-fold out-of-fold validation logits
    oof_logits = np.zeros((len(X_tr_vals), 2), dtype=float)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=2)
    for fit_idx, val_idx in skf.split(X_tr_vals, y_tr_vals):
        fold_scaler = StandardScaler().fit(X_tr_vals[fit_idx])
        fold_mlp = MLPClassifier(
            hidden_layer_sizes=(20,),
            activation="relu",
            solver="adam",
            alpha=2.0,
            learning_rate_init=0.005,
            max_iter=300,
            random_state=3,
        )
        fold_mlp.fit(fold_scaler.transform(X_tr_vals[fit_idx]), y_tr_vals[fit_idx])
        oof_logits[val_idx] = compute_logits(
            fold_mlp, fold_scaler.transform(X_tr_vals[val_idx])
        )

    opt = minimize_scalar(
        lambda log_t: log_loss(y_tr_vals, softmax(oof_logits / np.exp(log_t), axis=1)),
        bounds=(-2.0, 4.0),
        method="bounded",
    )
    temperature = float(np.exp(opt.x))

    # 2. Fit final scaler + neural network on full training split
    scaler = StandardScaler()
    X_train_std = scaler.fit_transform(X_tr_vals)
    X_test_std = scaler.transform(X_te_vals)

    model = MLPClassifier(
        hidden_layer_sizes=(20,),
        activation="relu",
        solver="adam",
        alpha=2.0,
        learning_rate_init=0.005,
        max_iter=300,
        random_state=3,
    )
    model.fit(X_train_std, y_tr_vals)

    # Raw vs temperature-scaled evaluation
    raw_test_prob = model.predict_proba(X_test_std)
    raw_test_loss = float(log_loss(y_te_vals, raw_test_prob))

    y_prob = predict_calibrated_proba(model, X_test_std, temperature)
    y_pred = np.argmax(y_prob, axis=1)
    prob_malignant = y_prob[:, 0]
    prob_benign = y_prob[:, 1]
    max_probs = y_prob.max(axis=1)

    train_prob = predict_calibrated_proba(model, X_train_std, temperature)
    train_acc = float(accuracy_score(y_tr_vals, np.argmax(train_prob, axis=1)))
    test_acc = float(accuracy_score(y_te_vals, y_pred))
    test_loss = float(log_loss(y_te_vals, y_prob))
    brier = float(brier_score_loss(y_te_vals, prob_benign))
    prec_malignant = float(precision_score(y_te_vals, y_pred, pos_label=0))
    rec_malignant = float(recall_score(y_te_vals, y_pred, pos_label=0))
    f1_malignant = float(f1_score(y_te_vals, y_pred, pos_label=0))
    f1_macro = float(f1_score(y_te_vals, y_pred, average="macro"))
    roc_auc = float(roc_auc_score(y_te_vals, prob_benign))
    cm = confusion_matrix(y_te_vals, y_pred, labels=[0, 1]).tolist()

    # Pick representative test samples for 1-click UI testing
    test_indices = list(X_test.index)
    mal_positions = [i for i, lbl in enumerate(y_te_vals) if lbl == 0]
    ben_positions = [i for i, lbl in enumerate(y_te_vals) if lbl == 1]

    # Pick clear (high, non-extreme) malignant/benign + closest borderline case
    mal_sorted = sorted(mal_positions, key=lambda i: prob_malignant[i])
    ben_sorted = sorted(ben_positions, key=lambda i: prob_benign[i])
    mal_pick = mal_sorted[int(len(mal_sorted) * 0.5)]
    ben_pick = ben_sorted[int(len(ben_sorted) * 0.5)]
    borderline = min(range(len(y_te_vals)), key=lambda i: abs(prob_benign[i] - 0.5))

    def build_sample(pos: int, key: str, title: str, subtitle: str) -> dict:
        row_idx = test_indices[pos]
        vals = [round(float(v), 6) for v in X.loc[row_idx].values]
        true_lbl = int(y.loc[row_idx])
        return {
            "key": key,
            "title": title,
            "subtitle": subtitle,
            "dataset_row": int(row_idx),
            "patient_id": int(df.loc[row_idx, "id"]) if "id" in df.columns else int(row_idx),
            "true_label": true_lbl,
            "true_label_name": "Malignant" if true_lbl == 0 else "Benign",
            "features": vals,
            "csv_row": ",".join(str(v) for v in vals),
        }

    samples = [
        build_sample(
            mal_pick,
            "malignant",
            "Malignant Sample",
            "Typical held-out malignant test case",
        ),
        build_sample(
            ben_pick,
            "benign",
            "Benign Sample",
            "Typical held-out benign test case",
        ),
        build_sample(
            borderline,
            "borderline",
            "Borderline Sample",
            "Closest-to-threshold held-out test case for inspection",
        ),
    ]

    loss_curve = [
        {"epoch": idx + 1, "loss": round(float(val), 5)}
        for idx, val in enumerate(model.loss_curve_)
    ]

    features_meta = format_feature_meta(df, feature_names, y)

    artifact = {
        "scaler": scaler,
        "model": model,
        "includes_scaler": False,
        "temperature": round(temperature, 6),
        "feature_names": feature_names,
        "label_map": {0: "Malignant", 1: "Benign"},
    }
    joblib.dump(artifact, MODEL_PATH)

    metadata = {
        "dataset": {
            "name": "Breast Cancer Wisconsin (Diagnostic)",
            "file": "breast-cancer.csv",
            "total_rows": int(len(df)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "num_features": len(feature_names),
            "class_counts": {
                "malignant": int((y == 0).sum()),
                "benign": int((y == 1).sum()),
            },
        },
        "architecture": {
            "layers": "Input(30) → Dense(20, ReLU) → Output(2, Softmax / T)",
            "optimizer": f"Adam (L2 alpha=2.0) + Temperature Scaling (T={temperature:.3f})",
            "scaler": "StandardScaler (fit on training split)",
            "split": "80% train / 20% test (random_state=2)",
            "epochs_run": int(model.n_iter_),
            "runtime": "scikit-learn MLPClassifier + 5-fold OOF logit scaling",
            "colab_keras_test_accuracy": 0.9561,
        },
        "metrics": {
            "train_accuracy": round(train_acc, 4),
            "test_accuracy": round(test_acc, 4),
            "raw_test_loss": round(raw_test_loss, 4),
            "test_loss": round(test_loss, 4),
            "brier_score": round(brier, 4),
            "temperature": round(temperature, 4),
            "precision_malignant": round(prec_malignant, 4),
            "recall_malignant": round(rec_malignant, 4),
            "f1_malignant": round(f1_malignant, 4),
            "f1_macro": round(f1_macro, 4),
            "roc_auc": round(roc_auc, 4),
            "median_confidence": round(float(np.median(max_probs)), 4),
            "max_confidence": round(float(max_probs.max()), 4),
            "confusion_matrix": cm,
        },
        "loss_curve": loss_curve,
        "features": features_meta,
        "samples": samples,
    }
    META_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Saved temperature-scaled model (T={temperature:.4f}) to {MODEL_PATH}")
    print(f"Epochs run: {model.n_iter_}")
    print(f"Train accuracy: {train_acc:.4f} | Test accuracy: {test_acc:.4f}")
    print(f"Raw test loss:  {raw_test_loss:.4f} -> Calibrated test loss: {test_loss:.4f}")
    print(f"Brier score:    {brier:.4f} | ROC-AUC: {roc_auc:.4f}")
    print(f"Confusion matrix [rows=true M/B, cols=pred M/B]: {cm}")
    print(f"Lowest 10 test confidences: {np.round(np.sort(max_probs)[:10], 4)}")
    print(
        "Buckets [50-90, 90-99, 99-99.9, 99.9+]:",
        int((max_probs < 0.9).sum()),
        int(((max_probs >= 0.9) & (max_probs < 0.99)).sum()),
        int(((max_probs >= 0.99) & (max_probs < 0.999)).sum()),
        int((max_probs >= 0.999).sum()),
    )


if __name__ == "__main__":
    main()
