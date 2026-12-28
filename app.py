"""Local Flask backend serving the Breast Cancer Detection web app."""

from __future__ import annotations

import io
import json
import math
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request
from scipy.special import softmax

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "breast_cancer_model.joblib"
META_PATH = BASE_DIR / "model" / "model_meta.json"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB CSV limit

if not MODEL_PATH.exists() or not META_PATH.exists():
    raise FileNotFoundError(
        "Model artifacts not found. Run `python train_model.py` first."
    )

ARTIFACT = joblib.load(MODEL_PATH)
SCALER = ARTIFACT.get("scaler")
MODEL = ARTIFACT["model"]
INCLUDES_SCALER = bool(ARTIFACT.get("includes_scaler", False))
TEMPERATURE = float(ARTIFACT.get("temperature", 1.0))
FEATURE_NAMES: list[str] = ARTIFACT["feature_names"]
META: dict = json.loads(META_PATH.read_text(encoding="utf-8"))
FEATURE_META: list[dict] = META["features"]
EXPECTED_COUNT = len(FEATURE_NAMES)


def parse_csv_row(raw: str) -> list[float]:
    """Parse a comma/space/newline separated row of numbers, stripping (), [], etc."""
    cleaned = raw.strip()
    if not cleaned:
        raise ValueError("Please paste 30 comma-separated numeric values.")
    # Allow pasting straight from Python tuple/list like (17.99, 10.38, ...)
    cleaned = cleaned.strip("()[]{}")
    tokens = [t.strip() for t in re.split(r"[\s,;]+", cleaned) if t.strip()]
    if len(tokens) != EXPECTED_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_COUNT} feature values, but found {len(tokens)}."
        )
    values = []
    for i, tok in enumerate(tokens):
        try:
            num = float(tok)
        except ValueError as exc:
            raise ValueError(f"Value #{i + 1} ('{tok}') is not a valid number.") from exc
        if not math.isfinite(num):
            raise ValueError(f"Value #{i + 1} must be a finite number.")
        values.append(num)
    return values


def validate_features(values: list) -> list[float]:
    if not isinstance(values, list) or len(values) != EXPECTED_COUNT:
        count = len(values) if isinstance(values, list) else 0
        raise ValueError(
            f"Expected {EXPECTED_COUNT} feature values, but received {count}."
        )
    result = []
    for i, val in enumerate(values):
        try:
            num = float(val)
        except (TypeError, ValueError) as exc:
            label = FEATURE_META[i]["label"]
            raise ValueError(f"'{label}' must be a valid number.") from exc
        if not math.isfinite(num):
            label = FEATURE_META[i]["label"]
            raise ValueError(f"'{label}' must be a finite number.")
        result.append(num)
    return result


def compute_top_signals(values: list[float], limit: int = 8) -> list[dict]:
    """Compute standardized directional signals comparing input vs class means."""
    signals = []
    for val, fm in zip(values, FEATURE_META):
        std = fm["std"] or 1.0
        mean_m = fm["mean_malignant"]
        mean_b = fm["mean_benign"]
        midpoint = 0.5 * (mean_m + mean_b)
        separation = (mean_m - mean_b) / std

        # Positive score => input leans toward Malignant mean; negative => toward Benign mean
        direction_sign = 1.0 if separation >= 0 else -1.0
        z_from_mid = (val - midpoint) / std
        score = z_from_mid * direction_sign * min(abs(separation), 2.5)

        signals.append(
            {
                "name": fm["name"],
                "label": fm["label"],
                "value": round(val, 6),
                "mean_malignant": mean_m,
                "mean_benign": mean_b,
                "z_score": round((val - fm["mean"]) / std, 2),
                "score": round(score, 3),
                "abs_score": abs(score),
                "direction": "malignant" if score >= 0 else "benign",
            }
        )

    signals.sort(key=lambda s: s["abs_score"], reverse=True)
    top = signals[:limit]
    max_abs = max((s["abs_score"] for s in top), default=1.0) or 1.0
    for s in top:
        s["strength_pct"] = round(min(100.0, (s["abs_score"] / max_abs) * 100.0), 1)
    return top


def compute_proba(X_raw: np.ndarray) -> np.ndarray:
    X_in = X_raw if INCLUDES_SCALER else SCALER.transform(X_raw)
    raw_probs = MODEL.predict_proba(X_in)
    if TEMPERATURE == 1.0:
        return raw_probs
    logits = np.log(np.clip(raw_probs, 1e-12, 1.0 - 1e-12))
    return softmax(logits / TEMPERATURE, axis=1)


def predict_single(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=float).reshape(1, -1)
    probs = compute_proba(arr)[0]
    p_mal = float(probs[0])
    p_ben = float(probs[1])
    pred_label = int(np.argmax(probs))
    diagnosis = "Malignant" if pred_label == 0 else "Benign"
    confidence = max(p_mal, p_ben)

    if p_mal >= 0.70:
        risk_tier = "High Malignant Signal"
        risk_code = "high"
    elif p_mal <= 0.30:
        risk_tier = "Low Malignant Signal"
        risk_code = "low"
    else:
        risk_tier = "Borderline / Uncertain"
        risk_code = "borderline"

    return {
        "prediction_label": pred_label,
        "diagnosis": diagnosis,
        "probabilities": {
            "malignant": round(p_mal, 4),
            "benign": round(p_ben, 4),
        },
        "confidence": round(confidence, 4),
        "risk_tier": risk_tier,
        "risk_code": risk_code,
        "top_features": compute_top_signals(values, limit=8),
        "features": values,
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "features": EXPECTED_COUNT})


@app.route("/api/meta")
def get_meta():
    return jsonify(META)


@app.route("/api/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or {}
    try:
        if "csv_row" in payload and payload["csv_row"] is not None:
            values = parse_csv_row(str(payload["csv_row"]))
        elif "features" in payload:
            values = validate_features(payload["features"])
        else:
            raise ValueError("Provide either 'features' (30 numbers) or 'csv_row'.")
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    result = predict_single(values)
    return jsonify(result)


@app.route("/api/predict-batch", methods=["POST"])
def predict_batch():
    file = request.files.get("file")
    if file is None or not file.filename:
        return jsonify({"error": "Please upload a CSV file."}), 400

    try:
        raw_bytes = file.read()
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        return jsonify({"error": f"Could not read CSV file: {exc}"}), 400

    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
    if len(df) == 0:
        return jsonify({"error": "The uploaded CSV has no rows."}), 400

    has_truth = False
    truth_labels = None
    ids = None

    if "id" in df.columns:
        ids = df["id"].tolist()

    if "diagnosis" in df.columns:
        mapped = df["diagnosis"].map({"M": 0, "B": 1, 0: 0, 1: 1, "0": 0, "1": 1})
        if mapped.notna().all():
            has_truth = True
            truth_labels = mapped.astype(int).values

    # Match exact feature columns if present; otherwise accept 30 numeric columns
    if all(col in df.columns for col in FEATURE_NAMES):
        X_df = df[FEATURE_NAMES]
    else:
        drop_cols = [c for c in ("id", "diagnosis", "label", "target") if c in df.columns]
        X_df = df.drop(columns=drop_cols)
        if X_df.shape[1] != EXPECTED_COUNT:
            return jsonify(
                {
                    "error": (
                        f"Expected the 30 breast cancer feature columns, "
                        f"but found {X_df.shape[1]} columns."
                    )
                }
            ), 400

    try:
        X_vals = X_df.astype(float).values
    except ValueError:
        return jsonify({"error": "All 30 feature columns must contain numeric values."}), 400

    if not np.isfinite(X_vals).all():
        return jsonify({"error": "CSV contains missing (NaN) or infinite values."}), 400

    probs = compute_proba(X_vals)
    preds = np.argmax(probs, axis=1)

    malignant_count = int((preds == 0).sum())
    benign_count = int((preds == 1).sum())
    accuracy = None
    if has_truth and truth_labels is not None:
        accuracy = round(float((preds == truth_labels).mean()), 4)

    rows = []
    out_records = []
    for i in range(len(df)):
        row_id = str(ids[i]) if ids is not None else str(i + 1)
        pred_name = "Malignant" if preds[i] == 0 else "Benign"
        p_mal = round(float(probs[i, 0]), 4)
        p_ben = round(float(probs[i, 1]), 4)
        true_name = None
        match = None
        if has_truth and truth_labels is not None:
            true_name = "Malignant" if truth_labels[i] == 0 else "Benign"
            match = bool(preds[i] == truth_labels[i])

        record = {
            "row": i + 1,
            "id": row_id,
            "prediction": pred_name,
            "prob_malignant": p_mal,
            "prob_benign": p_ben,
        }
        if true_name is not None:
            record["actual"] = true_name
            record["match"] = match
        out_records.append(record)
        if i < 100:
            rows.append(record)

    csv_buf = io.StringIO()
    pd.DataFrame(out_records).to_csv(csv_buf, index=False)

    return jsonify(
        {
            "filename": file.filename,
            "total": int(len(df)),
            "malignant": malignant_count,
            "benign": benign_count,
            "has_actual": has_truth,
            "accuracy": accuracy,
            "preview": rows,
            "preview_truncated": len(df) > 100,
            "csv_download": csv_buf.getvalue(),
        }
    )


if __name__ == "__main__":
    print("Starting Breast Cancer Detection App at http://localhost:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
