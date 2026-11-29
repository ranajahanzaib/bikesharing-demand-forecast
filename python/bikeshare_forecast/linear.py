"""Portable regularized linear forecasting artifacts.

The estimator is trained on origin-safe feature rows and exported as plain JSON
so inference does not need to deserialize executable Python objects.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from typing import Any


def fit_ridge(payload: dict[str, Any], *, alpha: float = 1.0, holdout_size: int = 0) -> dict[str, Any]:
    """Fit a standardized Ridge model to a feature-frame artifact.

    The optional holdout is the latest contiguous block. Means, scales, and
    coefficients are fitted only on the earlier rows.
    """
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be a finite positive value")
    rows = payload.get("rows")
    if payload.get("artifact_type") != "feature_frame" or not isinstance(rows, list):
        raise ValueError("input must be a feature_frame artifact")
    if len(rows) < 3 or holdout_size < 0 or holdout_size >= len(rows) - 1:
        raise ValueError("need at least three feature rows and a holdout smaller than the training set")
    definitions = payload.get("features")
    if not isinstance(definitions, list) or any(not isinstance(item, dict) or not isinstance(item.get("feature_id"), str)
                                                for item in definitions):
        raise ValueError("feature frame must contain valid feature definitions")
    declared_feature_ids = [feature["feature_id"] for feature in definitions]
    feature_ids = [name for name in declared_feature_ids if any(
        isinstance(row, dict) and isinstance(row.get("features"), dict)
        and isinstance(row["features"].get(name), (int, float))
        and not isinstance(row["features"].get(name), bool)
        and math.isfinite(row["features"][name]) for row in rows
    )]
    if not feature_ids or len(feature_ids) != len(set(feature_ids)):
        raise ValueError("feature frame has no numeric features; provide available holiday or station metadata when required")
    usable = []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("timestamp"), str):
            raise ValueError("each feature row requires an ISO timestamp")
        timestamp = row["timestamp"]
        try:
            parsed_timestamp = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"invalid feature row timestamp {timestamp!r}") from exc
        if parsed_timestamp.tzinfo is None:
            raise ValueError("feature row timestamps must include a timezone offset")
        values = row.get("features", {})
        target = row.get("observed_value")
        if not isinstance(values, dict) or not isinstance(target, (int, float)) or not math.isfinite(target):
            continue
        vector = [values.get(name) for name in feature_ids]
        if all(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) for value in vector):
            usable.append((parsed_timestamp.astimezone(timezone.utc), row,
                           [float(value) for value in vector], float(target)))
    if len(usable) < 3 or (holdout_size and holdout_size >= len(usable) - 1):
        raise ValueError("too few complete feature rows after missing-value filtering")
    targets = {item[1].get("target") for item in usable}
    if len(targets) != 1 or not isinstance(next(iter(targets)), str):
        raise ValueError("train one target per feature artifact; mixed-target model fitting is not supported")

    usable.sort(key=lambda item: (item[0], item[1].get("location_id", "")))
    if holdout_size:
        # A holdout counts distinct target timestamps so rows from different
        # locations at the same instant cannot leak across the time boundary.
        timestamps = sorted({item[0] for item in usable})
        if holdout_size >= len(timestamps) - 1:
            raise ValueError("holdout must leave at least one earlier target timestamp for training")
        cutoff = timestamps[-holdout_size]
        training = [item for item in usable if item[0] < cutoff]
        validation = [item for item in usable if item[0] >= cutoff]
    else:
        training, validation = usable, []
    if len(training) < 2:
        raise ValueError("holdout leaves fewer than two complete training rows")
    means = [sum(vector[i] for _, _, vector, _ in training) / len(training) for i in range(len(feature_ids))]
    scales = []
    for i, mean in enumerate(means):
        variance = sum((vector[i] - mean) ** 2 for _, _, vector, _ in training) / len(training)
        scales.append(math.sqrt(variance) or 1.0)
    x = [[(vector[i] - means[i]) / scales[i] for i in range(len(feature_ids))] for _, _, vector, _ in training]
    y = [target for _, _, _, target in training]
    coef, intercept = _ridge_solve(x, y, alpha)
    predictions = [_predict(vector, means, scales, coef, intercept) for _, _, vector, _ in validation]
    if next(iter(targets)) != "net_flow":
        predictions = [max(0.0, prediction) for prediction in predictions]
    actuals = [target for _, _, _, target in validation]
    evaluation = None
    if validation:
        errors = [prediction - actual for prediction, actual in zip(predictions, actuals)]
        evaluation = {"n": len(actuals), "mae": sum(abs(error) for error in errors) / len(errors),
                      "rmse": math.sqrt(sum(error * error for error in errors) / len(errors)),
                      "validation_start": validation[0][1]["timestamp"], "validation_end": validation[-1][1]["timestamp"]}
    return {
        "schema_version": "1.0.0", "artifact_type": "linear_model", "model": "regularized_linear",
        "feature_set_id": payload.get("feature_set_id"), "feature_schema_hash": payload.get("feature_schema_hash"),
        "target": next(iter(targets)), "feature_ids": feature_ids, "means": means, "scales": scales, "coefficients": coef,
        "intercept": intercept, "alpha": alpha, "training_rows": len(training), "evaluation": evaluation,
        "input_feature_artifact_sha256": hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def predict_ridge(model: dict[str, Any], features: dict[str, Any]) -> float:
    if model.get("artifact_type") != "linear_model" or model.get("model") != "regularized_linear":
        raise ValueError("unsupported linear model artifact")
    ids = model.get("feature_ids", [])
    if not ids or any(not isinstance(features.get(name), (int, float)) or isinstance(features.get(name), bool)
                      or not math.isfinite(features[name]) for name in ids):
        raise ValueError("all model features must be present and finite")
    prediction = _predict([float(features[name]) for name in ids], model["means"], model["scales"],
                          model["coefficients"], model["intercept"])
    return prediction if model.get("target") == "net_flow" else max(0.0, prediction)


def _predict(vector: list[float], means: list[float], scales: list[float], coef: list[float], intercept: float) -> float:
    return intercept + sum(((value - means[i]) / scales[i]) * coef[i] for i, value in enumerate(vector))


def _ridge_solve(x: list[list[float]], y: list[float], alpha: float) -> tuple[list[float], float]:
    """Solve standardized Ridge using a Cholesky factorization."""
    rows, columns = len(x), len(x[0])
    y_mean = sum(y) / rows
    centered_y = [value - y_mean for value in y]
    gram = [[sum(row[i] * row[j] for row in x) + (alpha if i == j else 0.0)
             for j in range(columns)] for i in range(columns)]
    rhs = [sum(row[i] * value for row, value in zip(x, centered_y)) for i in range(columns)]
    lower = [[0.0] * columns for _ in range(columns)]
    for i in range(columns):
        for j in range(i + 1):
            residual = gram[i][j] - sum(lower[i][k] * lower[j][k] for k in range(j))
            if i == j:
                if residual <= 0 or not math.isfinite(residual):
                    raise ValueError("ridge system is numerically singular")
                lower[i][j] = math.sqrt(residual)
            else:
                lower[i][j] = residual / lower[j][j]
    forward = [0.0] * columns
    for i in range(columns):
        forward[i] = (rhs[i] - sum(lower[i][j] * forward[j] for j in range(i))) / lower[i][i]
    coef = [0.0] * columns
    for i in range(columns - 1, -1, -1):
        coef[i] = (forward[i] - sum(lower[j][i] * coef[j] for j in range(i + 1, columns))) / lower[i][i]
    return coef, y_mean


