"""CPU CatBoost training exported into the Rust portable tree format."""
from __future__ import annotations

import hashlib, json, math, tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .xgboost_model import _prepare_training_rows


def fit_catboost(payload: dict[str, Any], *, holdout_size: int = 0, n_estimators: int = 200,
                 learning_rate: float = 0.05, max_depth: int = 6,
                 feature_ids: list[str] | None = None) -> dict[str, Any]:
    rows, selected, training, validation, target = _prepare_training_rows(payload, holdout_size, feature_ids, "CatBoost")
    if (isinstance(n_estimators, bool) or not isinstance(n_estimators, int) or not 1 <= n_estimators <= 500
        or not math.isfinite(learning_rate) or not 0.005 <= learning_rate <= 0.3
        or isinstance(max_depth, bool) or not isinstance(max_depth, int) or not 1 <= max_depth <= 8
        or n_estimators * (2 ** max_depth) > 32_000):
        raise ValueError("CatBoost settings exceed bounds")
    try:
        import numpy as np
        from catboost import CatBoostRegressor
    except ImportError as exc:
        raise ValueError("CatBoost training requires the project dependency; run `make setup`") from exc
    learner = CatBoostRegressor(iterations=n_estimators, learning_rate=learning_rate, depth=max_depth,
        loss_function="RMSE", l2_leaf_reg=3, thread_count=1, random_seed=0,
        allow_writing_files=False, verbose=False, grow_policy="SymmetricTree")
    learner.fit(np.asarray([r[3] for r in training]), np.asarray([r[4] for r in training]))
    with tempfile.TemporaryDirectory(prefix="bikeshare-catboost-") as directory:
        path = Path(directory) / "model.json"
        learner.save_model(str(path), format="json")
        native = json.loads(path.read_text())
    dump, scale, offset = _convert_model(native, selected, max_depth)
    checked = training[:16] + validation[:16]
    predictions = [float(x) for x in learner.predict(np.asarray([r[3] for r in checked]))]
    for expected, actual in zip(predictions, (_predict(dump, r[3], scale, offset) for r in checked), strict=True):
        if not math.isfinite(actual) or abs(expected-actual) > 1e-7 * max(1.0, abs(expected)):
            raise ValueError("exported CatBoost trees do not match native predictions")
    valid_predictions = [_predict(dump, r[3], scale, offset) for r in validation]
    valid_predictions = valid_predictions if target == "net_flow" else [max(0.0, v) for v in valid_predictions]
    errors = [p-r[4] for p, r in zip(valid_predictions, validation, strict=True)]
    evaluation = None if not validation else {"n": len(validation), "timestamp_count": len({r[0] for r in validation}),
        "mae": sum(abs(e) for e in errors)/len(errors), "rmse": math.sqrt(sum(e*e for e in errors)/len(errors)),
        "validation_start": validation[0][0].isoformat(), "validation_end": validation[-1][0].isoformat()}
    return {"schema_version":"1.0.0", "artifact_type":"boosted_tree_model", "model":"catboost",
        "feature_set_id":payload.get("feature_set_id"), "feature_schema_hash":payload.get("feature_schema_hash"),
        "target":target, "feature_ids":selected, "tree_dump":dump, "prediction_transform":"identity",
        "base_scale":scale, "base_offset":offset,
        "training":{"objective":"RMSE", "count_output_policy":"clamp_to_zero", "n_estimators":n_estimators,
          "learning_rate":learning_rate, "leaves_per_tree":2 ** max_depth, "max_depth":max_depth, "num_threads":1,
          "seed":0, "holdout_timestamp_count":holdout_size}, "training_rows":len(training), "evaluation":evaluation,
        "input_feature_artifact_sha256":hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(",",":")).encode()).hexdigest(),
        "created_at":datetime.now(timezone.utc).isoformat()}


def _convert_model(native: dict[str, Any], names: list[str], max_depth: int) -> tuple[dict[str, Any], float, float]:
    trees = native.get("oblivious_trees")
    if not isinstance(trees,list) or not trees or len(trees)>500: raise ValueError("unsupported CatBoost tree array")
    converted=[]
    for tree in trees:
        splits, leaves=tree.get("splits"),tree.get("leaf_values")
        if not isinstance(splits,list) or not 1<=len(splits)<=max_depth or not isinstance(leaves,list) or len(leaves)!=(1<<len(splits)):
            raise ValueError("CatBoost tree exceeds bounds or has invalid leaf values")
        def expand(level: int, leaf: int) -> dict[str,Any]:
            if level==len(splits): return {"leaf_value":float(leaves[leaf])}
            split=splits[level]
            if split.get("split_type")!="FloatFeature": raise ValueError("CatBoost categorical splits are unsupported")
            index=int(split["float_feature_index"]); threshold=float(split["border"])
            if not 0<=index<len(names): raise ValueError("CatBoost split feature is outside model schema")
            return {"split_feature":index,"threshold":threshold,"decision_type":"<=",
                    "left_child":expand(level+1,leaf),"right_child":expand(level+1,leaf|(1<<level))}
        converted.append({"tree_structure":expand(0,0)})
    info=native.get("features_info",{}).get("float_features",[])
    if len(info)!=len(names) or any(item.get("has_nans") for item in info): raise ValueError("CatBoost float feature schema is unsupported")
    sb=native.get("scale_and_bias",[1.0,[0.0]]); scale,offset=float(sb[0]),float(sb[1][0])
    if not math.isfinite(scale) or not math.isfinite(offset): raise ValueError("invalid CatBoost scale or bias")
    return {"feature_names":names,"tree_info":converted},scale,offset


def _predict(dump: dict[str,Any], features: list[float], scale: float=1., offset: float=0.) -> float:
    def walk(node: dict[str,Any]) -> float:
        if "leaf_value" in node: return float(node["leaf_value"])
        side="left_child" if features[node["split_feature"]]<=float(node["threshold"]) else "right_child"
        return walk(node[side])
    return sum(walk(tree["tree_structure"]) for tree in dump["tree_info"])*scale+offset


def predict_catboost(model: dict[str,Any], feature_values: dict[str,Any]) -> float:
    if model.get("artifact_type")!="boosted_tree_model" or model.get("model")!="catboost": raise ValueError("unsupported CatBoost artifact")
    vector=[]
    for name in model.get("feature_ids",[]):
        value=feature_values.get(name)
        if isinstance(value,bool): value=int(value)
        if not isinstance(value,(int,float)) or not math.isfinite(value): raise ValueError(f"required CatBoost feature {name!r} is unavailable or non-finite")
        vector.append(float(value))
    result=_predict(model["tree_dump"],vector,model.get("base_scale",1.),model.get("base_offset",0.))
    if not math.isfinite(result): raise ValueError("CatBoost dump produced non-finite prediction")
    return result if model.get("target")=="net_flow" else max(0.,result)
