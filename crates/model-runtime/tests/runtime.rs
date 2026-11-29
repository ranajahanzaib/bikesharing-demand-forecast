use model_runtime::forecast_parquet;
use polars::prelude::{DataFrame, NamedFrom, ParquetWriter, Series};
use serde_json::json;
use std::fs::{self, File};

fn repository_path(path: &str) -> String {
    format!("{}/../../{path}", env!("CARGO_MANIFEST_DIR"))
}

fn write_demand_parquet(path: &std::path::Path, timestamps: &[&str], resolution: &str) {
    let mut frame = DataFrame::new(
        timestamps.len(),
        vec![
            Series::new(
                "timestamp".into(),
                timestamps
                    .iter()
                    .map(|item| item.to_string())
                    .collect::<Vec<_>>(),
            )
            .into(),
            Series::new("location_id".into(), vec!["A"; timestamps.len()]).into(),
            Series::new("target".into(), vec!["departures"; timestamps.len()]).into(),
            Series::new(
                "value".into(),
                (1..=timestamps.len())
                    .map(|value| value as f64)
                    .collect::<Vec<_>>(),
            )
            .into(),
            Series::new(
                "temporal_resolution".into(),
                vec![resolution; timestamps.len()],
            )
            .into(),
            Series::new(
                "timezone".into(),
                vec!["America/Montreal"; timestamps.len()],
            )
            .into(),
        ],
    )
    .unwrap();
    ParquetWriter::new(File::create(path).unwrap())
        .finish(&mut frame)
        .unwrap();
}

fn write_model(path: &std::path::Path) {
    let config = repository_path("configs/features/default.json");
    let registry = feature_engine::FeatureRegistry::from_path(config).unwrap();
    let model = json!({
        "schema_version": "1.0.0",
        "artifact_type": "linear_model",
        "model": "regularized_linear",
        "feature_set_id": registry.feature_set_id,
        "feature_schema_hash": registry.schema_hash().unwrap(),
        "target": "departures",
        "feature_ids": ["calendar.hour"],
        "means": [0.0],
        "scales": [1.0],
        "coefficients": [0.0],
        "intercept": 4.0
    });
    fs::write(path, serde_json::to_vec(&model).unwrap()).unwrap();
}

fn write_lightgbm_model(path: &std::path::Path) {
    let config = repository_path("configs/features/default.json");
    let registry = feature_engine::FeatureRegistry::from_path(config).unwrap();
    let model = json!({
        "schema_version": "1.0.0",
        "artifact_type": "boosted_tree_model",
        "model": "lightgbm",
        "feature_set_id": registry.feature_set_id,
        "feature_schema_hash": registry.schema_hash().unwrap(),
        "target": "departures",
        "feature_ids": ["calendar.is_weekend"],
        "prediction_transform": "exponential",
        "lightgbm_dump": {
            "feature_names": ["calendar.is_weekend"],
            "tree_info": [{
                "tree_structure": {
                    "split_feature": 0,
                    "threshold": "0.5",
                    "decision_type": "<=",
                    "left_child": {"leaf_value": 4.0_f64.ln()},
                    "right_child": {"leaf_value": 9.0_f64.ln()}
                }
            }]
        }
    });
    fs::write(path, serde_json::to_vec(&model).unwrap()).unwrap();
}

fn write_xgboost_model(path: &std::path::Path) {
    let config = repository_path("configs/features/default.json");
    let registry = feature_engine::FeatureRegistry::from_path(config).unwrap();
    let model = json!({
        "schema_version": "1.0.0",
        "artifact_type": "boosted_tree_model",
        "model": "xgboost",
        "feature_set_id": registry.feature_set_id,
        "feature_schema_hash": registry.schema_hash().unwrap(),
        "target": "departures",
        "feature_ids": ["calendar.hour"],
        "prediction_transform": "exponential",
        "tree_dump": {
            "feature_names": ["calendar.hour"],
            "tree_info": [{
                "tree_structure": {
                    "split_feature": 0,
                    "threshold": 14.0,
                    "decision_type": "<",
                    "left_child": {"leaf_value": 1.0_f64.ln()},
                    "right_child": {"leaf_value": 9.0_f64.ln()}
                }
            }]
        }
    });
    fs::write(path, serde_json::to_vec(&model).unwrap()).unwrap();
}

fn write_catboost_model(path: &std::path::Path) {
    let registry = feature_engine::FeatureRegistry::from_path(repository_path(
        "configs/features/default.json",
    ))
    .unwrap();
    let model = json!({"schema_version":"1.0.0", "artifact_type":"boosted_tree_model", "model":"catboost",
        "feature_set_id":registry.feature_set_id, "feature_schema_hash":registry.schema_hash().unwrap(),
        "target":"departures", "feature_ids":["calendar.hour"], "prediction_transform":"identity",
        "base_scale":2.0, "base_offset":1.0,
        "tree_dump":{"feature_names":["calendar.hour"],"tree_info":[{"tree_structure":{
            "split_feature":0,"threshold":14.0,"decision_type":"<=",
            "left_child":{"leaf_value":2.0},"right_child":{"leaf_value":4.0}}}]}});
    fs::write(path, serde_json::to_vec(&model).unwrap()).unwrap();
}

#[test]
fn loads_portable_linear_model_and_forecasts_from_parquet() {
    let directory = tempfile::tempdir().unwrap();
    let parquet = directory.path().join("demand.parquet");
    let model = directory.path().join("model.json");
    write_demand_parquet(
        &parquet,
        &["2024-07-01T16:00:00Z", "2024-07-01T17:00:00Z"],
        "1h",
    );
    write_model(&model);

    let payload = forecast_parquet(
        &parquet,
        &model,
        repository_path("configs/features/default.json"),
    )
    .unwrap();
    let forecasts = payload["forecasts"].as_array().unwrap();
    assert_eq!(forecasts.len(), 1);
    assert_eq!(forecasts[0]["point_prediction"], 4.0);
    assert_eq!(forecasts[0]["target_timestamp"], "2024-07-01T18:00:00Z");
    assert_eq!(payload["configuration"]["runtime"], "rust");
}

#[test]
fn loads_lightgbm_numeric_tree_and_maps_boolean_features() {
    let directory = tempfile::tempdir().unwrap();
    let parquet = directory.path().join("demand.parquet");
    let model = directory.path().join("lightgbm.json");
    write_demand_parquet(
        &parquet,
        &["2024-07-01T16:00:00Z", "2024-07-01T17:00:00Z"],
        "1h",
    );
    write_lightgbm_model(&model);

    let payload = forecast_parquet(
        &parquet,
        &model,
        repository_path("configs/features/default.json"),
    )
    .unwrap();
    assert_eq!(payload["model"], "lightgbm");
    assert_eq!(payload["forecasts"][0]["point_prediction"], 4.0);
}

#[test]
fn loads_xgboost_tree_and_preserves_strict_split_comparison() {
    let directory = tempfile::tempdir().unwrap();
    let parquet = directory.path().join("demand.parquet");
    let model = directory.path().join("xgboost.json");
    write_demand_parquet(
        &parquet,
        &["2024-07-01T16:00:00Z", "2024-07-01T17:00:00Z"],
        "1h",
    );
    write_xgboost_model(&model);

    let payload = forecast_parquet(
        &parquet,
        &model,
        repository_path("configs/features/default.json"),
    )
    .unwrap();
    assert_eq!(payload["model"], "xgboost");
    let prediction = payload["forecasts"][0]["point_prediction"]
        .as_f64()
        .unwrap();
    assert!((prediction - 9.0).abs() < 1e-12);
}

#[test]
fn loads_catboost_tree_and_applies_scale_and_bias() {
    let directory = tempfile::tempdir().unwrap();
    let parquet = directory.path().join("demand.parquet");
    let model = directory.path().join("catboost.json");
    write_demand_parquet(
        &parquet,
        &["2024-07-01T16:00:00Z", "2024-07-01T17:00:00Z"],
        "1h",
    );
    write_catboost_model(&model);
    let payload = forecast_parquet(
        &parquet,
        &model,
        repository_path("configs/features/default.json"),
    )
    .unwrap();
    assert_eq!(payload["model"], "catboost");
    assert_eq!(payload["forecasts"][0]["point_prediction"], 5.0);
}

#[test]
fn rejects_irregular_parquet_series_instead_of_forecasting_through_gaps() {
    let directory = tempfile::tempdir().unwrap();
    let parquet = directory.path().join("demand.parquet");
    let model = directory.path().join("model.json");
    write_demand_parquet(
        &parquet,
        &["2024-07-01T16:00:00Z", "2024-07-01T18:00:00Z"],
        "1h",
    );
    write_model(&model);

    let error = forecast_parquet(
        &parquet,
        &model,
        repository_path("configs/features/default.json"),
    )
    .unwrap_err();
    assert!(error.to_string().contains("irregular or missing interval"));
}

#[test]
fn daily_forecast_uses_next_local_midnight_across_spring_dst() {
    let directory = tempfile::tempdir().unwrap();
    let parquet = directory.path().join("demand.parquet");
    let model = directory.path().join("model.json");
    write_demand_parquet(
        &parquet,
        &[
            "2024-03-09T05:00:00Z",
            "2024-03-10T05:00:00Z",
            "2024-03-11T04:00:00Z",
        ],
        "1d",
    );
    write_model(&model);

    let payload = forecast_parquet(
        &parquet,
        &model,
        repository_path("configs/features/default.json"),
    )
    .unwrap();
    assert_eq!(
        payload["forecasts"][0]["target_timestamp"],
        "2024-03-12T04:00:00Z"
    );
}
