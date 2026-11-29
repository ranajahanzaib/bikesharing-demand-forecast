"""Bounded XGBoost training exported as numeric trees for the Rust runtime."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from typing import Any


def _prepare_training_rows(payload: dict[str, Any], holdout_size: int,
                           feature_ids: list[str] | None, backend: str):
    rows, declared_ids = payload.get("rows"), payload.get("features")
    if payload.get("artifact_type") != "feature_frame" or not isinstance(rows, list) or len(rows) < 3:
        raise ValueError("input must be a feature_frame artifact containing at least three rows")
    if len(rows) > 100_000 or not isinstance(declared_ids, list) or len(declared_ids) > 256:
        raise ValueError(f"local {backend} training is bounded to 100000 rows and 256 declared features")
    declared = [item.get("feature_id") for item in declared_ids if isinstance(item, dict)]
    if len(declared) != len(declared_ids) or not declared or any(not isinstance(x, str) for x in declared) or len(set(declared)) != len(declared):
        raise ValueError("feature frame has missing or duplicate feature IDs")
    available = [name for name in declared if any(isinstance(row, dict) and isinstance(row.get("features"), dict)
        and (isinstance(row["features"].get(name), bool) or isinstance(row["features"].get(name), (int,float))
             and math.isfinite(row["features"][name])) for row in rows)]
    if feature_ids is not None and (not feature_ids or any(x not in available for x in feature_ids)):
        raise ValueError(f"requested {backend} feature IDs must be available numeric features")
    selected = list(feature_ids) if feature_ids is not None else available
    if not selected: raise ValueError("feature frame has no available numeric features")
    usable=[]
    for row in rows:
        if not isinstance(row,dict) or not isinstance(row.get("timestamp"),str): raise ValueError("each feature row requires an ISO timestamp")
        try: timestamp=datetime.fromisoformat(row["timestamp"].replace("Z","+00:00"))
        except ValueError as exc: raise ValueError(f"invalid feature row timestamp {row['timestamp']!r}") from exc
        if timestamp.tzinfo is None: raise ValueError("feature row timestamps must include a timezone offset")
        target, values=row.get("observed_value"),row.get("features")
        if not isinstance(target,(int,float)) or isinstance(target,bool) or not math.isfinite(target) or not isinstance(values,dict): continue
        vector=[]
        for name in selected:
            value=values.get(name)
            if isinstance(value,bool): value=int(value)
            if not isinstance(value,(int,float)) or not math.isfinite(value): break
            vector.append(float(value))
        else: usable.append((timestamp.astimezone(timezone.utc),str(row.get("location_id","")),str(row.get("target","")),vector,float(target)))
    if len(usable)<3: raise ValueError("too few complete numeric feature rows")
    targets={item[2] for item in usable}
    if len(targets)!=1 or not next(iter(targets)): raise ValueError("train one target per feature artifact; mixed-target fitting is unsupported")
    usable.sort(key=lambda item:(item[0],item[1])); timestamps=sorted({item[0] for item in usable})
    if isinstance(holdout_size,bool) or not isinstance(holdout_size,int) or holdout_size<0 or holdout_size>=len(timestamps)-1:
        if holdout_size != 0: raise ValueError("holdout must leave at least one earlier target timestamp for training")
    cutoff=timestamps[-holdout_size] if holdout_size else None
    training=[item for item in usable if cutoff is None or item[0]<cutoff]
    validation=[item for item in usable if cutoff is not None and item[0]>=cutoff]
    if len(training)<2: raise ValueError("holdout leaves fewer than two training rows")
    return rows,selected,training,validation,next(iter(targets))


def fit_xgboost(
    payload: dict[str, Any], *, holdout_size: int = 0, n_estimators: int = 200,
    learning_rate: float = 0.05, num_leaves: int = 31, max_depth: int = 8,
    feature_ids: list[str] | None = None,
) -> dict[str, Any]:
    if (isinstance(holdout_size, bool) or not isinstance(holdout_size, int) or holdout_size < 0
            or isinstance(n_estimators, bool) or not isinstance(n_estimators, int) or not 1 <= n_estimators <= 500
            or not math.isfinite(learning_rate) or not 0.005 <= learning_rate <= 0.3
            or isinstance(num_leaves, bool) or not isinstance(num_leaves, int) or not 2 <= num_leaves <= 128
            or isinstance(max_depth, bool) or not isinstance(max_depth, int) or not 1 <= max_depth <= 12
            or n_estimators * num_leaves > 32_000):
        raise ValueError("XGBoost settings exceed bounds (estimators 1..500, learning rate .005.. .3, leaves 2..128, depth 1..12, estimators × leaves <= 32000)")
    rows, declared_ids = payload.get("rows"), payload.get("features")
    if payload.get("artifact_type") != "feature_frame" or not isinstance(rows, list) or len(rows) < 3:
        raise ValueError("input must be a feature_frame artifact containing at least three rows")
    if len(rows) > 100_000 or not isinstance(declared_ids, list) or len(declared_ids) > 256:
        raise ValueError("local XGBoost training is bounded to 100000 rows and 256 declared features")
    if any(not isinstance(item, dict) for item in declared_ids):
        raise ValueError("feature frame must contain feature definitions")
    declared = [item.get("feature_id") for item in declared_ids]
    if not declared or any(not isinstance(item, str) for item in declared) or len(set(declared)) != len(declared):
        raise ValueError("feature frame has missing or duplicate feature IDs")
    available = [name for name in declared if any(
        isinstance(row, dict) and isinstance(row.get("features"), dict)
        and (isinstance(row["features"].get(name), bool)
             or isinstance(row["features"].get(name), (int, float)) and math.isfinite(row["features"][name]))
        for row in rows
    )]
    if feature_ids is not None and (not feature_ids or any(name not in available for name in feature_ids)):
        raise ValueError("requested XGBoost feature IDs must be available numeric features in the training rows")
    selected = list(feature_ids) if feature_ids is not None else available
    if not selected:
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
        target, values = row.get("observed_value"), row.get("features")
        if (not isinstance(target, (int, float)) or isinstance(target, bool) or not math.isfinite(target)
                or not isinstance(values, dict)):
            continue
        vector = []
        for name in selected:
            value = values.get(name)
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
    objective = "reg:squarederror" if target == "net_flow" or any(row[4] < 0 for row in training) else "count:poisson"
    try:
        import numpy as np
        import xgboost as xgb
    except ImportError as exc:
        raise ValueError("XGBoost training requires the project dependency; run `make setup`") from exc
    names = [f"f{index}" for index in range(len(selected))]
    matrix = np.asarray([row[3] for row in training], dtype=float)
    train_set = xgb.DMatrix(matrix, label=np.asarray([row[4] for row in training], dtype=float), feature_names=names)
    parameters = {"objective": objective, "eta": learning_rate, "max_depth": max_depth,
                  "max_leaves": num_leaves, "grow_policy": "lossguide", "tree_method": "hist",
                  "max_bin": 127, "min_child_weight": 10, "lambda": 1.0, "nthread": 1,
                  "seed": 0, "base_score": 0.0 if objective == "reg:squarederror" else 1.0,
                  "max_delta_step": 0.7 if objective == "count:poisson" else 0.0,
                  "verbosity": 0}
    booster = xgb.train(parameters, train_set, num_boost_round=n_estimators)
    dump = {"feature_names": selected,
            "tree_info": [{"tree_structure": _convert_tree(json.loads(tree), len(selected))}
                          for tree in booster.get_dump(dump_format="json")]}
    transform = "identity" if objective == "reg:squarederror" else "exponential"

    parity_rows = training[:16] + validation[:16]
    parity_matrix = xgb.DMatrix(np.asarray([row[3] for row in parity_rows], dtype=float), feature_names=names)
    reference = [float(value) for value in booster.predict(parity_matrix)]
    exported = [_predict_dump(dump, row[3], transform) for row in parity_rows]
    for expected, actual in zip(reference, exported, strict=True):
        if target != "net_flow":
            expected, actual = max(0.0, expected), max(0.0, actual)
        if not math.isfinite(actual) or abs(expected - actual) > 1e-4 * max(1.0, abs(expected)):
            raise ValueError("exported XGBoost trees do not match native XGBoost predictions")

    predictions = [float(value) for value in booster.predict(xgb.DMatrix(
        np.asarray([row[3] for row in validation], dtype=float), feature_names=names))] if validation else []
    if target != "net_flow":
        predictions = [max(0.0, value) for value in predictions]
    errors = [prediction - row[4] for prediction, row in zip(predictions, validation, strict=True)]
    evaluation = None if not validation else {
        "n": len(validation), "timestamp_count": len({row[0] for row in validation}),
        "mae": sum(abs(error) for error in errors) / len(errors),
        "rmse": math.sqrt(sum(error * error for error in errors) / len(errors)),
        "validation_start": validation[0][0].isoformat(), "validation_end": validation[-1][0].isoformat(),
    }
    return {
        "schema_version": "1.0.0", "artifact_type": "boosted_tree_model", "model": "xgboost",
        "feature_set_id": payload.get("feature_set_id"), "feature_schema_hash": payload.get("feature_schema_hash"),
        "target": target, "feature_ids": selected, "tree_dump": dump, "prediction_transform": transform,
        "training": {"objective": objective, "n_estimators": n_estimators, "learning_rate": learning_rate,
                     "num_leaves": num_leaves, "max_depth": max_depth, "max_bin": 127,
                     "num_threads": 1, "seed": 0, "base_score": parameters["base_score"],
                     "holdout_timestamp_count": holdout_size},
        "training_rows": len(training), "evaluation": evaluation,
        "input_feature_artifact_sha256": hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def _convert_tree(node: dict[str, Any], feature_count: int) -> dict[str, Any]:
    if "leaf" in node:
        return {"leaf_value": float(node["leaf"])}
    name = node.get("split")
    if not isinstance(name, str) or not name.startswith("f"):
        raise ValueError("XGBoost artifact contains an unsupported non-numeric split")
    try:
        feature_index = int(name[1:])
        threshold = float(node["split_condition"])
        children = {int(child["nodeid"]): child for child in node["children"]}
        left, right = children[int(node["yes"])], children[int(node["no"])]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("XGBoost JSON tree has an invalid numeric split") from exc
    if not 0 <= feature_index < feature_count:
        raise ValueError("XGBoost split references a feature outside the model schema")
    return {"split_feature": feature_index, "threshold": threshold, "decision_type": "<",
            "left_child": _convert_tree(left, feature_count), "right_child": _convert_tree(right, feature_count)}


def _predict_dump(dump: dict[str, Any], features: list[float], transform: str) -> float:
    import struct
    f32_features = [struct.unpack("f", struct.pack("f", v))[0] for v in features]

    def walk(node: dict[str, Any], depth: int = 0) -> float:
        if depth > 12:
            raise ValueError("XGBoost tree exceeds supported depth")
        if "leaf_value" in node:
            return float(node["leaf_value"])
        index = node["split_feature"]
        threshold = struct.unpack("f", struct.pack("f", float(node["threshold"])))[0]
        side = "left_child" if (f32_features[index] < threshold if node["decision_type"] == "<" else f32_features[index] <= threshold) else "right_child"
        return walk(node[side], depth + 1)
    raw = sum(walk(tree["tree_structure"]) for tree in dump["tree_info"])
    return math.exp(raw) if transform == "exponential" else raw


def predict_xgboost(model: dict[str, Any], feature_values: dict[str, Any]) -> float:
    if model.get("artifact_type") != "boosted_tree_model" or model.get("model") != "xgboost":
        raise ValueError("unsupported XGBoost model artifact")
    feature_ids = model.get("feature_ids")
    if not isinstance(feature_ids, list) or not feature_ids:
        raise ValueError("XGBoost artifact has no feature IDs")
    vector = []
    for feature_id in feature_ids:
        value = feature_values.get(feature_id)
        if isinstance(value, bool):
            value = int(value)
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"required XGBoost feature {feature_id!r} is unavailable or non-finite")
        vector.append(float(value))
    prediction = _predict_dump(model.get("tree_dump", {}), vector, model.get("prediction_transform", "identity"))
    if not math.isfinite(prediction):
        raise ValueError("XGBoost tree dump produced a non-finite prediction")
    return prediction if model.get("target") == "net_flow" else max(0.0, prediction)
