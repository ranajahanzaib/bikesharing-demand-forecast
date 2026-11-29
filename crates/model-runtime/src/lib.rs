use chrono::{DateTime, Datelike, Duration, SecondsFormat, TimeZone, Utc};
use chrono_tz::Tz;
use feature_engine::FeatureRegistry;
use polars::prelude::*;
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashSet};
use std::error::Error;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

type RuntimeResult<T> = Result<T, Box<dyn Error>>;

#[derive(Clone, Debug)]
struct Observation {
    timestamp: DateTime<Utc>,
    location_id: String,
    target: String,
    value: f64,
    temporal_resolution: String,
    timezone: String,
}

#[derive(Debug, Deserialize)]
struct LinearModel {
    schema_version: String,
    artifact_type: String,
    model: String,
    feature_set_id: String,
    feature_schema_hash: String,
    target: String,
    feature_ids: Vec<String>,
    means: Vec<f64>,
    scales: Vec<f64>,
    coefficients: Vec<f64>,
    intercept: f64,
}

#[derive(Debug, Deserialize)]
struct BoostedTreeModel {
    schema_version: String,
    artifact_type: String,
    model: String,
    feature_set_id: String,
    feature_schema_hash: String,
    target: String,
    feature_ids: Vec<String>,
    #[serde(alias = "lightgbm_dump")]
    tree_dump: Value,
    prediction_transform: String,
    #[serde(default = "default_scale")]
    base_scale: f64,
    #[serde(default)]
    base_offset: f64,
}

fn default_scale() -> f64 {
    1.0
}

enum RuntimeModel {
    Linear(LinearModel),
    Boosted(BoostedTreeModel),
}

impl RuntimeModel {
    fn target(&self) -> &str {
        match self {
            Self::Linear(model) => &model.target,
            Self::Boosted(model) => &model.target,
        }
    }
    fn name(&self) -> &str {
        match self {
            Self::Linear(model) => &model.model,
            Self::Boosted(model) => &model.model,
        }
    }
}

/// Generate one-step predictions from a portable model and normalized Parquet input.
pub fn forecast_parquet(
    data_path: impl AsRef<Path>,
    model_path: impl AsRef<Path>,
    feature_config_path: impl AsRef<Path>,
) -> RuntimeResult<Value> {
    let data_path = data_path.as_ref();
    let model_path = model_path.as_ref();
    let registry = FeatureRegistry::from_path(feature_config_path.as_ref())
        .map_err(|error| format!("load feature registry: {error}"))?;
    let model_text = fs::read_to_string(model_path)?;
    let model_value: Value = serde_json::from_str(&model_text)?;
    let model = match model_value.get("artifact_type").and_then(Value::as_str) {
        Some("linear_model") => {
            let model: LinearModel = serde_json::from_value(model_value)?;
            validate_model(&model, &registry)?;
            RuntimeModel::Linear(model)
        }
        Some("boosted_tree_model") => {
            let model: BoostedTreeModel = serde_json::from_value(model_value)?;
            validate_boosted_model(&model, &registry)?;
            RuntimeModel::Boosted(model)
        }
        _ => return Err("unsupported model artifact type".into()),
    };

    let frame = ParquetReader::new(File::open(data_path)?).finish()?;
    let timestamps = frame.column("timestamp")?.str()?;
    let locations = frame.column("location_id")?.str()?;
    let targets = frame.column("target")?.str()?;
    let values = frame.column("value")?.f64()?;
    let resolutions = frame.column("temporal_resolution")?.str()?;
    let timezones = frame.column("timezone")?.str()?;
    let mut grouped = BTreeMap::<(String, String), Vec<Observation>>::new();
    for index in 0..frame.height() {
        let timestamp = timestamps
            .get(index)
            .and_then(parse_timestamp)
            .ok_or_else(|| format!("Parquet row {} has an invalid timestamp", index + 1))?;
        let location_id = locations
            .get(index)
            .filter(|value| !value.trim().is_empty())
            .ok_or_else(|| format!("Parquet row {} has an empty location_id", index + 1))?
            .to_owned();
        let target = targets
            .get(index)
            .ok_or_else(|| format!("Parquet row {} has a missing target", index + 1))?
            .to_owned();
        let value = values
            .get(index)
            .filter(|value| value.is_finite())
            .ok_or_else(|| format!("Parquet row {} has an invalid value", index + 1))?;
        let observation = Observation {
            timestamp,
            location_id: location_id.clone(),
            target: target.clone(),
            value,
            temporal_resolution: resolutions.get(index).unwrap_or("fixed").to_owned(),
            timezone: timezones.get(index).unwrap_or("UTC").to_owned(),
        };
        grouped
            .entry((location_id, target))
            .or_default()
            .push(observation);
    }

    let mut forecasts = Vec::new();
    for ((location, target), mut rows) in grouped {
        if target != model.target() {
            continue;
        }
        rows.sort_by_key(|row| row.timestamp);
        let fixed_interval = validate_regular(&rows)?;
        let last = rows.last().ok_or("series is empty")?;
        let target_timestamp = next_timestamp(last, fixed_interval)?;
        let history = rows.iter().map(|row| row.value).collect::<Vec<_>>();
        let station_metadata = BTreeMap::new();
        let features = registry
            .compute(
                target_timestamp,
                &last.timezone,
                &history,
                &last.temporal_resolution,
                &station_metadata,
                None,
            )
            .map_err(|error| format!("compute features for {location}: {error}"))?;
        let point_prediction = predict(&model, &features)?;
        forecasts.push(json!({
            "location_id": location,
            "target": target,
            "forecast_origin": last.timestamp.to_rfc3339_opts(SecondsFormat::AutoSi, true),
            "target_timestamp": target_timestamp.to_rfc3339_opts(SecondsFormat::AutoSi, true),
            "horizon": 1,
            "point_prediction": point_prediction,
        }));
    }
    if forecasts.is_empty() {
        return Err(format!(
            "Parquet input contains no series for model target {:?}",
            model.target()
        )
        .into());
    }
    Ok(json!({
        "schema_version": "1.0.0",
        "model": model.name(),
        "input": data_path,
        "input_sha256": sha256_file(data_path)?,
        "model_artifact": model_path,
        "configuration": {
            "feature_set_id": registry.feature_set_id,
            "feature_schema_hash": registry.schema_hash().map_err(|error| format!("hash feature schema: {error}"))?,
            "horizon": 1,
            "runtime": "rust",
        },
        "created_at": Utc::now().to_rfc3339_opts(SecondsFormat::AutoSi, true),
        "forecasts": forecasts,
    }))
}

pub fn write_forecast(
    path: impl AsRef<Path>,
    payload: &Value,
    overwrite: bool,
) -> RuntimeResult<()> {
    let path = path.as_ref();
    if path.exists() && !overwrite {
        return Err(format!(
            "refusing to overwrite existing result {}; pass --overwrite",
            path.display()
        )
        .into());
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let temporary = temporary_path(path);
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)?;
    serde_json::to_writer_pretty(&mut file, payload)?;
    file.write_all(b"\n")?;
    file.sync_all()?;
    if overwrite {
        fs::rename(&temporary, path)?;
    } else {
        fs::hard_link(&temporary, path)?;
        fs::remove_file(&temporary)?;
    }
    Ok(())
}

fn validate_model(model: &LinearModel, registry: &FeatureRegistry) -> RuntimeResult<()> {
    if model.schema_version != "1.0.0"
        || model.artifact_type != "linear_model"
        || model.model != "regularized_linear"
    {
        return Err("unsupported model artifact schema or type".into());
    }
    if model.feature_set_id != registry.feature_set_id
        || model.feature_schema_hash != registry.schema_hash()?
    {
        return Err("model feature set/hash does not match the feature registry".into());
    }
    let size = model.feature_ids.len();
    if size == 0
        || model.means.len() != size
        || model.scales.len() != size
        || model.coefficients.len() != size
    {
        return Err("linear model feature arrays have inconsistent dimensions".into());
    }
    if model.feature_ids.iter().collect::<HashSet<_>>().len() != size {
        return Err("linear model contains duplicate feature identifiers".into());
    }
    let registered_ids = registry
        .features
        .iter()
        .map(|feature| feature.feature_id.as_str())
        .collect::<HashSet<_>>();
    if model
        .feature_ids
        .iter()
        .any(|feature_id| !registered_ids.contains(feature_id.as_str()))
    {
        return Err("model requires a feature missing from the selected feature registry".into());
    }
    if !matches!(
        model.target.as_str(),
        "departures" | "arrivals" | "total_activity" | "net_flow"
    ) {
        return Err("model target is unsupported".into());
    }
    if model
        .means
        .iter()
        .chain(&model.scales)
        .chain(&model.coefficients)
        .any(|value| !value.is_finite())
        || !model.intercept.is_finite()
        || model.scales.iter().any(|value| *value <= 0.0)
    {
        return Err("linear model contains non-finite values or invalid feature scales".into());
    }
    Ok(())
}

fn validate_boosted_model(
    model: &BoostedTreeModel,
    registry: &FeatureRegistry,
) -> RuntimeResult<()> {
    if model.schema_version != "1.0.0"
        || model.artifact_type != "boosted_tree_model"
        || !matches!(model.model.as_str(), "lightgbm" | "xgboost" | "catboost")
    {
        return Err("unsupported boosted tree model artifact schema or type".into());
    }
    if model.feature_set_id != registry.feature_set_id
        || model.feature_schema_hash != registry.schema_hash()?
    {
        return Err("model feature set/hash does not match the feature registry".into());
    }
    if model.feature_ids.is_empty()
        || model.feature_ids.iter().collect::<HashSet<_>>().len() != model.feature_ids.len()
    {
        return Err("boosted tree model has no features or duplicate feature identifiers".into());
    }
    let registered = registry
        .features
        .iter()
        .map(|feature| feature.feature_id.as_str())
        .collect::<HashSet<_>>();
    if model
        .feature_ids
        .iter()
        .any(|id| !registered.contains(id.as_str()))
    {
        return Err("model requires a feature missing from the selected feature registry".into());
    }
    if !matches!(
        model.target.as_str(),
        "departures" | "arrivals" | "total_activity" | "net_flow"
    ) {
        return Err("model target is unsupported".into());
    }
    if !matches!(
        model.prediction_transform.as_str(),
        "identity" | "exponential"
    ) {
        return Err("boosted tree prediction transform is unsupported".into());
    }
    if !model.base_scale.is_finite() || !model.base_offset.is_finite() {
        return Err("boosted tree base scale or offset is invalid".into());
    }
    let trees = model
        .tree_dump
        .get("tree_info")
        .and_then(Value::as_array)
        .ok_or("boosted tree dump is missing tree_info")?;
    let dump_features = model
        .tree_dump
        .get("feature_names")
        .and_then(Value::as_array)
        .ok_or("boosted tree dump is missing feature_names")?
        .iter()
        .map(|name| name.as_str())
        .collect::<Vec<_>>();
    if dump_features.len() != model.feature_ids.len()
        || dump_features
            .iter()
            .zip(&model.feature_ids)
            .any(|(dump, expected)| *dump != Some(expected.as_str()))
    {
        return Err("tree dump feature order does not match the model feature schema".into());
    }
    if trees.is_empty() || trees.len() > 500 {
        return Err("boosted tree count is outside supported bounds".into());
    }
    for tree in trees {
        validate_tree_node(&tree["tree_structure"], model.feature_ids.len(), 0)?;
    }
    Ok(())
}

fn validate_tree_node(node: &Value, feature_count: usize, depth: usize) -> RuntimeResult<()> {
    if depth > 12 {
        return Err("boosted tree depth exceeds supported bounds".into());
    }
    if let Some(value) = node.get("leaf_value") {
        return if value.as_f64().is_some_and(f64::is_finite) {
            Ok(())
        } else {
            Err("boosted tree contains an invalid leaf value".into())
        };
    }
    let feature = node
        .get("split_feature")
        .and_then(Value::as_u64)
        .ok_or("invalid LightGBM split feature")? as usize;
    if feature >= feature_count {
        return Err("boosted tree split feature is outside model schema".into());
    }
    let threshold = tree_threshold(node)?;
    if !threshold.is_finite()
        || !matches!(
            node.get("decision_type").and_then(Value::as_str),
            Some("<=") | Some("<")
        )
    {
        return Err("boosted tree uses an unsupported split type or threshold".into());
    }
    validate_tree_node(&node["left_child"], feature_count, depth + 1)?;
    validate_tree_node(&node["right_child"], feature_count, depth + 1)
}

fn tree_threshold(node: &Value) -> RuntimeResult<f64> {
    node.get("threshold")
        .and_then(Value::as_f64)
        .or_else(|| {
            node.get("threshold")
                .and_then(Value::as_str)
                .and_then(|value| value.parse().ok())
        })
        .ok_or_else(|| "invalid LightGBM split threshold".into())
}

fn predict(model: &RuntimeModel, features: &BTreeMap<String, Value>) -> RuntimeResult<f64> {
    let prediction = match model {
        RuntimeModel::Linear(model) => predict_linear(model, features)?,
        RuntimeModel::Boosted(model) => predict_boosted(model, features)?,
    };
    if !prediction.is_finite() {
        return Err("model produced a non-finite prediction".into());
    }
    Ok(if model.target() == "net_flow" {
        prediction
    } else {
        prediction.max(0.0)
    })
}

fn predict_linear(model: &LinearModel, features: &BTreeMap<String, Value>) -> RuntimeResult<f64> {
    let mut prediction = model.intercept;
    for index in 0..model.feature_ids.len() {
        let feature = features
            .get(&model.feature_ids[index])
            .and_then(Value::as_f64)
            .ok_or_else(|| {
                format!(
                    "required feature {:?} is unavailable or non-numeric",
                    model.feature_ids[index]
                )
            })?;
        prediction +=
            (feature - model.means[index]) / model.scales[index] * model.coefficients[index];
    }
    if !prediction.is_finite() {
        return Err("linear model produced a non-finite prediction".into());
    }
    Ok(prediction)
}

fn predict_boosted(
    model: &BoostedTreeModel,
    features: &BTreeMap<String, Value>,
) -> RuntimeResult<f64> {
    let values = model
        .feature_ids
        .iter()
        .map(|feature_id| {
            features
                .get(feature_id)
                .and_then(|value| {
                    value.as_f64().or_else(|| {
                        value
                            .as_bool()
                            .map(|boolean| if boolean { 1.0 } else { 0.0 })
                    })
                })
                .filter(|value| value.is_finite())
                .ok_or_else(|| {
                    format!("required feature {feature_id:?} is unavailable or non-numeric")
                })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let trees = model.tree_dump["tree_info"]
        .as_array()
        .ok_or("invalid LightGBM tree_info")?;
    let mut prediction = 0.0;
    for tree in trees {
        prediction += evaluate_tree(&tree["tree_structure"], &values, 0)?;
    }
    prediction = prediction * model.base_scale + model.base_offset;
    if model.prediction_transform == "exponential" {
        prediction = prediction.exp();
    }
    Ok(prediction)
}

fn evaluate_tree(node: &Value, features: &[f64], depth: usize) -> RuntimeResult<f64> {
    if depth > 12 {
        return Err("boosted tree depth exceeds supported bounds".into());
    }
    if let Some(value) = node.get("leaf_value").and_then(Value::as_f64) {
        return Ok(value);
    }
    let index = node
        .get("split_feature")
        .and_then(Value::as_u64)
        .ok_or("invalid LightGBM split feature")? as usize;
    let threshold = tree_threshold(node)?;
    let goes_left = match node.get("decision_type").and_then(Value::as_str) {
        Some("<=") => features[index] <= threshold,
        Some("<") => (features[index] as f32) < (threshold as f32),
        _ => return Err("unsupported boosted tree split type".into()),
    };
    let child = if goes_left {
        &node["left_child"]
    } else {
        &node["right_child"]
    };
    evaluate_tree(child, features, depth + 1)
}

fn validate_regular(rows: &[Observation]) -> RuntimeResult<Duration> {
    if rows.len() < 2 {
        return Err("each forecast series requires at least two observations".into());
    }
    let first = &rows[0];
    if rows.iter().any(|row| {
        row.location_id != first.location_id
            || row.target != first.target
            || row.temporal_resolution != first.temporal_resolution
            || row.timezone != first.timezone
    }) {
        return Err("series identity, resolution, and timezone must be consistent".into());
    }
    let zone = first
        .timezone
        .parse::<Tz>()
        .map_err(|_| format!("unknown IANA timezone {:?}", first.timezone))?;
    let fixed_interval = rows[1].timestamp - rows[0].timestamp;
    if fixed_interval <= Duration::zero() {
        return Err("timestamps must be strictly increasing".into());
    }
    for pair in rows.windows(2) {
        let previous = pair[0].timestamp;
        let current = pair[1].timestamp;
        let expected = match first.temporal_resolution.as_str() {
            "15m" => Some(previous + Duration::minutes(15)),
            "30m" => Some(previous + Duration::minutes(30)),
            "1h" => Some(previous + Duration::hours(1)),
            "1d" | "1w" => {
                let days = if first.temporal_resolution == "1d" {
                    1
                } else {
                    7
                };
                let local = previous.with_timezone(&zone);
                local
                    .date_naive()
                    .checked_add_days(chrono::Days::new(days))
                    .and_then(|date| {
                        zone.with_ymd_and_hms(date.year(), date.month(), date.day(), 0, 0, 0)
                            .single()
                            .map(|value| value.with_timezone(&Utc))
                    })
            }
            "fixed" => Some(previous + fixed_interval),
            resolution => {
                return Err(format!("unsupported temporal resolution {resolution:?}").into());
            }
        };
        if expected != Some(current) {
            return Err(format!(
                "irregular or missing interval after {}",
                previous.to_rfc3339()
            )
            .into());
        }
    }
    Ok(fixed_interval)
}

fn next_timestamp(last: &Observation, fixed_interval: Duration) -> RuntimeResult<DateTime<Utc>> {
    let zone = last
        .timezone
        .parse::<Tz>()
        .map_err(|_| format!("unknown IANA timezone {:?}", last.timezone))?;
    let next = match last.temporal_resolution.as_str() {
        "15m" => last.timestamp + Duration::minutes(15),
        "30m" => last.timestamp + Duration::minutes(30),
        "1h" => last.timestamp + Duration::hours(1),
        "fixed" => last.timestamp + fixed_interval,
        "1d" | "1w" => {
            let days = if last.temporal_resolution == "1d" {
                1
            } else {
                7
            };
            let local = last.timestamp.with_timezone(&zone);
            let date = local
                .date_naive()
                .checked_add_days(chrono::Days::new(days))
                .ok_or("forecast date is outside supported calendar range")?;
            zone.with_ymd_and_hms(date.year(), date.month(), date.day(), 0, 0, 0)
                .single()
                .ok_or("next local calendar boundary is ambiguous or nonexistent")?
                .with_timezone(&Utc)
        }
        resolution => return Err(format!("unsupported temporal resolution {resolution:?}").into()),
    };
    Ok(next)
}

fn parse_timestamp(value: &str) -> Option<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(value)
        .ok()
        .map(|timestamp| timestamp.with_timezone(&Utc))
}

fn sha256_file(path: &Path) -> RuntimeResult<String> {
    let mut file = File::open(path)?;
    let mut digest = Sha256::new();
    let mut buffer = [0_u8; 64 * 1024];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        digest.update(&buffer[..count]);
    }
    Ok(digest
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect())
}

fn temporary_path(path: &Path) -> PathBuf {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    path.with_file_name(format!(".{name}.{}.part", std::process::id()))
}

#[cfg(test)]
mod lightgbm_tests {
    use super::{evaluate_tree, validate_tree_node};
    use serde_json::json;

    #[test]
    fn numeric_tree_routes_boundaries_and_validates_schema() {
        let tree = json!({
            "split_feature": 1,
            "threshold": "3.5",
            "decision_type": "<=",
            "left_child": {"leaf_value": 2.0},
            "right_child": {"leaf_value": -1.0}
        });
        validate_tree_node(&tree, 2, 0).expect("numeric tree should validate");
        assert_eq!(evaluate_tree(&tree, &[99.0, 3.5], 0).unwrap(), 2.0);
        assert_eq!(evaluate_tree(&tree, &[99.0, 3.5001], 0).unwrap(), -1.0);
        assert!(validate_tree_node(&tree, 1, 0).is_err());
    }
}
