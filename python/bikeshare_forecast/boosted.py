"""Bounded LightGBM training for versioned supervised feature artifacts."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from typing import Any


def fit_lightgbm(
    payload: dict[str, Any], *, holdout_size: int = 0, n_estimators: int = 200,
    learning_rate: float = 0.05, num_leaves: int = 31, max_depth: int = 8,
    feature_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Fit a bounded LightGBM regressor, splitting validation by timestamp."""
    if (isinstance(holdout_size, bool) or not isinstance(holdout_size, int) or holdout_size < 0
            or isinstance(n_estimators, bool) or not isinstance(n_estimators, int) or not 1 <= n_estimators <= 500
            or not math.isfinite(learning_rate) or not 0.005 <= learning_rate <= 0.3
            or isinstance(num_leaves, bool) or not isinstance(num_leaves, int) or not 2 <= num_leaves <= 128
            or isinstance(max_depth, bool) or not isinstance(max_depth, int) or not 1 <= max_depth <= 12
            or n_estimators * num_leaves > 32_000):
        raise ValueError("LightGBM settings exceed bounds (estimators 1..500, learning rate .005.. .3, leaves 2..128, depth 1..12, estimators × leaves <= 32000)")
    rows = payload.get("rows")
    definitions = payload.get("features")
    if payload.get("artifact_type") != "feature_frame" or not isinstance(rows, list) or len(rows) < 3:
        raise ValueError("input must be a feature_frame artifact containing at least three rows")
    if not isinstance(definitions, list) or any(not isinstance(item, dict) for item in definitions):
        raise ValueError("feature frame must contain feature definitions")
    if len(rows) > 100_000 or len(definitions) > 256:
        raise ValueError("local LightGBM training is bounded to 100000 rows and 256 declared features")
    declared_feature_ids = [item.get("feature_id") for item in definitions]
    if not declared_feature_ids or any(not isinstance(item, str) for item in declared_feature_ids) or len(set(declared_feature_ids)) != len(declared_feature_ids):
        raise ValueError("feature frame has missing or duplicate feature IDs")
    available_feature_ids = [feature_id for feature_id in declared_feature_ids if any(
        isinstance(row, dict) and isinstance(row.get("features"), dict)
        and (isinstance(row["features"].get(feature_id), bool)
             or isinstance(row["features"].get(feature_id), (int, float))
             and math.isfinite(row["features"][feature_id])) for row in rows
    )]
    if feature_ids is not None and (not feature_ids or any(feature_id not in available_feature_ids for feature_id in feature_ids)):
        raise ValueError("requested LightGBM feature IDs must be available numeric features in the training rows")
    feature_ids = list(feature_ids) if feature_ids is not None else available_feature_ids
    if not feature_ids:
        raise ValueError("feature frame has no available numeric features")

    usable = []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("timestamp"), str):
            raise ValueError("each feature row requires an ISO timestamp")
        try:
            timestamp = datetime.fromisoformat(row["timestamp"].replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"invalid feature row timestamp {row['timestamp']!r}") from exc
        if timestamp.tzinfo is None:
            raise ValueError("feature row timestamps must include a timezone offset")
        target = row.get("observed_value")
        values = row.get("features")
        if (not isinstance(target, (int, float)) or isinstance(target, bool) or not math.isfinite(target)
                or not isinstance(values, dict)):
            continue
        vector = []
        for feature_id in feature_ids:
            value = values.get(feature_id)
            if isinstance(value, bool):
                value = int(value)
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                break
            vector.append(float(value))
        else:
            usable.append((timestamp.astimezone(timezone.utc), str(row.get("location_id", "")),
                           str(row.get("target", "")), vector, float(target)))
    if len(usable) < 3:
        raise ValueError("too few complete numeric feature rows")
    targets = {item[2] for item in usable}
    if len(targets) != 1 or not next(iter(targets)):
        raise ValueError("train one target per feature artifact; mixed-target fitting is unsupported")
    usable.sort(key=lambda item: (item[0], item[1]))
    timestamps = sorted({item[0] for item in usable})
    if holdout_size >= len(timestamps) - 1:
        raise ValueError("holdout must leave at least one earlier target timestamp for training")
    cutoff = timestamps[-holdout_size] if holdout_size else None
    training = [item for item in usable if cutoff is None or item[0] < cutoff]
    validation = [item for item in usable if cutoff is not None and item[0] >= cutoff]
    if len(training) < 2:
        raise ValueError("holdout leaves fewer than two training rows")
    target = next(iter(targets))
    objective = "regression" if target == "net_flow" or any(item[4] < 0 for item in training) else "poisson"
    try:
        import lightgbm as lgb
        import numpy as np
    except ImportError as exc:
        raise ValueError("LightGBM training requires the project dependency; run `make setup`") from exc

    parameters = {
        "objective": objective, "learning_rate": learning_rate, "num_leaves": num_leaves,
        "max_depth": max_depth, "max_bin": 127, "min_data_in_leaf": 10,
        "lambda_l2": 1.0, "num_threads": 1, "seed": 0, "deterministic": True,
        "force_col_wise": True, "verbosity": -1,
    }
    train_set = lgb.Dataset(np.asarray([item[3] for item in training], dtype=float),
                            label=np.asarray([item[4] for item in training], dtype=float),
                            feature_name=feature_ids, free_raw_data=False)
    booster = lgb.train(parameters, train_set, num_boost_round=n_estimators)
    predictions = [float(value) for value in booster.predict(
        np.asarray([item[3] for item in validation], dtype=float))] if validation else []
    if target != "net_flow":
        predictions = [max(0.0, value) for value in predictions]
    if any(not math.isfinite(value) for value in predictions):
        raise ValueError("LightGBM returned a non-finite holdout prediction")
    model_dump = booster.dump_model()
    parity_rows = (training[:16] + validation[:16])
    parity_vectors = np.asarray([item[3] for item in parity_rows], dtype=float)
    reference_predictions = [float(value) for value in booster.predict(parity_vectors)]
    exported_predictions = [_predict_dump(model_dump, item[3], objective) for item in parity_rows]
    for reference, exported in zip(reference_predictions, exported_predictions, strict=True):
        if target != "net_flow":
            reference = max(0.0, reference)
            exported = max(0.0, exported)
        if not math.isfinite(exported) or abs(reference - exported) > 1e-8 * max(1.0, abs(reference)):
            raise ValueError("exported LightGBM tree dump does not match native LightGBM predictions")
    actuals = [item[4] for item in validation]
    evaluation = None
    if validation:
        errors = [prediction - actual for prediction, actual in zip(predictions, actuals, strict=True)]
        evaluation = {
            "n": len(actuals), "timestamp_count": len({item[0] for item in validation}),
            "mae": sum(abs(error) for error in errors) / len(errors),
            "rmse": math.sqrt(sum(error * error for error in errors) / len(errors)),
            "validation_start": validation[0][0].isoformat(), "validation_end": validation[-1][0].isoformat(),
        }
    return {
        "schema_version": "1.0.0", "artifact_type": "boosted_tree_model", "model": "lightgbm",
        "feature_set_id": payload.get("feature_set_id"), "feature_schema_hash": payload.get("feature_schema_hash"),
        "target": target, "feature_ids": feature_ids,
        "training": {"objective": objective, "n_estimators": n_estimators, "learning_rate": learning_rate,
                     "num_leaves": num_leaves, "max_depth": max_depth, "max_bin": 127,
                     "num_threads": 1, "seed": 0, "holdout_timestamp_count": holdout_size},
        "training_rows": len(training), "evaluation": evaluation,
        "tree_dump": model_dump,
        "prediction_transform": "exponential" if objective == "poisson" else "identity",
        "input_feature_artifact_sha256": hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def _predict_dump(model_dump: dict[str, Any], features: list[float], objective: str) -> float:
    def predict_node(node: dict[str, Any], depth: int = 0) -> float:
        if depth > 12:
            raise ValueError("exported LightGBM tree exceeds the supported depth")
        if "leaf_value" in node:
            return float(node["leaf_value"])
        index = node.get("split_feature")
        threshold = float(node["threshold"])
        if not isinstance(index, int) or not 0 <= index < len(features):
            raise ValueError("exported LightGBM tree references an invalid feature")
        side = "left_child" if features[index] <= threshold else "right_child"
        child = node.get(side)
        if not isinstance(child, dict):
            raise ValueError("exported LightGBM tree is missing a child node")
        return predict_node(child, depth + 1)

    total = sum(predict_node(tree["tree_structure"]) for tree in model_dump["tree_info"])
    return math.exp(total) if objective == "poisson" else total


def predict_lightgbm(model: dict[str, Any], feature_values: dict[str, Any]) -> float:
    """Predict from the Rust-compatible JSON tree dump."""
    if model.get("artifact_type") != "boosted_tree_model" or model.get("model") != "lightgbm":
        raise ValueError("unsupported LightGBM model artifact")
    feature_ids = model.get("feature_ids")
    if not isinstance(feature_ids, list) or not feature_ids:
        raise ValueError("LightGBM artifact has no feature IDs")
    vector = []
    for feature_id in feature_ids:
        value = feature_values.get(feature_id)
        if isinstance(value, bool):
            value = int(value)
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"required LightGBM feature {feature_id!r} is unavailable or non-finite")
        vector.append(float(value))
    objective = model.get("training", {}).get("objective")
    prediction = _predict_dump(model.get("tree_dump", model.get("lightgbm_dump", {})), vector,
                               "poisson" if objective == "poisson" else "regression")
    if not math.isfinite(prediction):
        raise ValueError("LightGBM tree dump produced a non-finite prediction")
    return prediction if model.get("target") == "net_flow" else max(0.0, prediction)
