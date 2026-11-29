use chrono::{DateTime, Datelike, Timelike, Utc};
use chrono_tz::Tz;
use serde::Deserialize;
use serde_json::{Map, Number, Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::Path;

const RESOLUTIONS: &[&str] = &["15m", "30m", "1h", "1d", "1w", "fixed"];

#[derive(Clone, Debug, Deserialize)]
pub struct FeatureRegistry {
    pub schema_version: String,
    pub feature_set_id: String,
    #[serde(default = "default_version")]
    pub implementation_version: String,
    pub features: Vec<FeatureDefinition>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct FeatureDefinition {
    #[serde(rename = "id")]
    pub feature_id: String,
    pub kind: String,
    pub dtype: String,
    pub description: String,
    pub dependencies: Vec<String>,
    pub availability: String,
    pub missing_policy: String,
    pub supported_resolutions: Vec<String>,
    #[serde(default)]
    pub historical_window: usize,
    #[serde(flatten)]
    pub parameters: Map<String, Value>,
}

fn default_version() -> String {
    "1".to_owned()
}

impl FeatureRegistry {
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref();
        let source = fs::read_to_string(path).map_err(|error| {
            format!(
                "could not read feature configuration {}: {error}",
                path.display()
            )
        })?;
        let registry: Self = serde_json::from_str(&source).map_err(|error| {
            format!("invalid feature configuration {}: {error}", path.display())
        })?;
        registry.validate()?;
        Ok(registry)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != "1.0.0" {
            return Err("feature configuration must use schema_version 1.0.0".to_owned());
        }
        if self.feature_set_id.trim().is_empty() {
            return Err("feature_set_id cannot be empty".to_owned());
        }
        let mut ids = HashSet::new();
        for feature in &self.features {
            if feature.feature_id.trim().is_empty() || !ids.insert(&feature.feature_id) {
                return Err(format!(
                    "empty or duplicate feature identifier {:?}",
                    feature.feature_id
                ));
            }
            if !matches!(
                feature.kind.as_str(),
                "calendar" | "holiday" | "lag" | "rolling" | "ewm" | "trend" | "station"
            ) {
                return Err(format!("unsupported feature kind {:?}", feature.kind));
            }
            if !matches!(feature.missing_policy.as_str(), "null" | "zero" | "fail") {
                return Err(format!(
                    "unsupported missing policy on {}",
                    feature.feature_id
                ));
            }
            if !matches!(
                feature.availability.as_str(),
                "known_at_origin" | "observed_before_origin"
            ) {
                return Err(format!(
                    "unsupported availability assumption on {}",
                    feature.feature_id
                ));
            }
            if feature
                .supported_resolutions
                .iter()
                .any(|value| !RESOLUTIONS.contains(&value.as_str()))
            {
                return Err(format!(
                    "unsupported resolution declared on {}",
                    feature.feature_id
                ));
            }
            match feature.kind.as_str() {
                "calendar" | "station" if feature.parameter_str("field").is_none() => {
                    return Err(format!(
                        "feature {} requires a string field parameter",
                        feature.feature_id
                    ));
                }
                "lag" if feature.positive_parameter("lag").is_none() => {
                    return Err(format!(
                        "feature {} requires a positive integer lag",
                        feature.feature_id
                    ));
                }
                "rolling"
                    if feature.positive_parameter("window").is_none()
                        || !matches!(
                            feature.parameter_str("statistic"),
                            Some("mean" | "median" | "std" | "min" | "max")
                        ) =>
                {
                    return Err(format!(
                        "feature {} requires a positive window and supported statistic",
                        feature.feature_id
                    ));
                }
                "ewm" if feature.positive_parameter("span").is_none() => {
                    return Err(format!(
                        "feature {} requires a positive integer span",
                        feature.feature_id
                    ));
                }
                "trend" if feature.positive_parameter("window").is_none() => {
                    return Err(format!(
                        "feature {} requires a positive integer window",
                        feature.feature_id
                    ));
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Hash uses the same canonical object and field names as the Python registry.
    pub fn schema_hash(&self) -> Result<String, String> {
        let canonical = json!({
            "feature_set_id": self.feature_set_id,
            "implementation_version": self.implementation_version,
            "features": self.features.iter().map(|feature| {
                feature.canonical_value(&self.implementation_version)
            }).collect::<Vec<_>>(),
        });
        let bytes = serde_json::to_vec(&canonical).map_err(|error| error.to_string())?;
        let digest = Sha256::digest(bytes);
        Ok(digest.iter().map(|byte| format!("{byte:02x}")).collect())
    }

    pub fn compute(
        &self,
        target_timestamp: DateTime<Utc>,
        timezone_name: &str,
        history: &[f64],
        temporal_resolution: &str,
        station_metadata: &BTreeMap<String, Value>,
        holiday_dates: Option<&HashSet<String>>,
    ) -> Result<BTreeMap<String, Value>, String> {
        self.validate()?;
        if !RESOLUTIONS.contains(&temporal_resolution) {
            return Err(format!(
                "unsupported temporal resolution {temporal_resolution:?}"
            ));
        }
        let zone = timezone_name
            .parse::<Tz>()
            .map_err(|_| format!("unknown IANA timezone {timezone_name:?}"))?;
        if history.iter().any(|value| !value.is_finite()) {
            return Err("historical demand values must be finite".to_owned());
        }
        let local = target_timestamp.with_timezone(&zone);
        let hour_fraction =
            local.hour() as f64 + local.minute() as f64 / 60.0 + local.second() as f64 / 3600.0;
        let weekday_fraction = local.weekday().num_days_from_monday() as f64 + hour_fraction / 24.0;
        let calendar = BTreeMap::from([
            ("hour", json!(local.hour())),
            ("weekday", json!(local.weekday().num_days_from_monday())),
            ("day", json!(local.day())),
            ("month", json!(local.month())),
            ("quarter", json!((local.month() - 1) / 3 + 1)),
            (
                "is_weekend",
                json!(local.weekday().num_days_from_monday() >= 5),
            ),
            (
                "hour_sin",
                json!((2.0 * std::f64::consts::PI * hour_fraction / 24.0).sin()),
            ),
            (
                "hour_cos",
                json!((2.0 * std::f64::consts::PI * hour_fraction / 24.0).cos()),
            ),
            (
                "weekday_sin",
                json!((2.0 * std::f64::consts::PI * weekday_fraction / 7.0).sin()),
            ),
            (
                "weekday_cos",
                json!((2.0 * std::f64::consts::PI * weekday_fraction / 7.0).cos()),
            ),
        ]);
        let mut result = BTreeMap::new();
        for definition in &self.features {
            if !definition
                .supported_resolutions
                .iter()
                .any(|item| item == temporal_resolution)
            {
                result.insert(
                    definition.feature_id.clone(),
                    self.missing(definition, "resolution unsupported")?,
                );
                continue;
            }
            let value = match definition.kind.as_str() {
                "calendar" => definition
                    .parameter_str("field")
                    .and_then(|field| calendar.get(field).cloned()),
                "holiday" => Some(match holiday_dates {
                    None => Value::Null,
                    Some(dates) => json!(dates.contains(&local.date_naive().to_string())),
                }),
                "station" => definition
                    .parameter_str("field")
                    .and_then(|field| station_metadata.get(field).cloned()),
                "lag" => definition.positive_parameter("lag").and_then(|lag| {
                    (history.len() >= lag).then(|| json!(history[history.len() - lag]))
                }),
                "rolling" => definition.positive_parameter("window").and_then(|window| {
                    if history.len() < window {
                        return None;
                    }
                    let sample = &history[history.len() - window..];
                    match definition.parameter_str("statistic")? {
                        "mean" => number(sample.iter().sum::<f64>() / sample.len() as f64),
                        "median" => number(median(sample)),
                        "std" => {
                            let mean = sample.iter().sum::<f64>() / sample.len() as f64;
                            number(
                                (sample
                                    .iter()
                                    .map(|value| (value - mean).powi(2))
                                    .sum::<f64>()
                                    / sample.len() as f64)
                                    .sqrt(),
                            )
                        }
                        "min" => number(sample.iter().copied().fold(f64::INFINITY, f64::min)),
                        "max" => number(sample.iter().copied().fold(f64::NEG_INFINITY, f64::max)),
                        _ => None,
                    }
                }),
                "ewm" => definition.positive_parameter("span").and_then(|span| {
                    if history.len() < span {
                        return None;
                    }
                    let sample = &history[history.len() - span..];
                    let alpha = 2.0 / (sample.len() as f64 + 1.0);
                    let mut result = sample[0];
                    for value in &sample[1..] {
                        result = alpha * value + (1.0 - alpha) * result;
                    }
                    number(result)
                }),
                "trend" => definition.positive_parameter("window").and_then(|window| {
                    if history.len() < 2 * window {
                        return None;
                    }
                    let previous = &history[history.len() - 2 * window..history.len() - window];
                    let recent = &history[history.len() - window..];
                    let previous_mean = previous.iter().sum::<f64>() / window as f64;
                    let recent_mean = recent.iter().sum::<f64>() / window as f64;
                    number(recent_mean - previous_mean)
                }),
                _ => None,
            };
            let final_value = match value {
                Some(value) if !value.is_null() => value,
                _ => self.missing(definition, "input unavailable")?,
            };
            result.insert(definition.feature_id.clone(), final_value);
        }
        Ok(result)
    }

    fn missing(&self, definition: &FeatureDefinition, reason: &str) -> Result<Value, String> {
        match definition.missing_policy.as_str() {
            "null" => Ok(Value::Null),
            "zero" => Ok(json!(0.0)),
            "fail" => Err(format!(
                "feature {} unavailable: {reason}",
                definition.feature_id
            )),
            _ => Err(format!(
                "unsupported missing policy on {}",
                definition.feature_id
            )),
        }
    }
}

impl FeatureDefinition {
    fn parameter_str(&self, name: &str) -> Option<&str> {
        self.parameters.get(name)?.as_str()
    }

    fn positive_parameter(&self, name: &str) -> Option<usize> {
        self.parameters
            .get(name)?
            .as_u64()
            .and_then(|value| usize::try_from(value).ok())
            .filter(|value| *value > 0)
    }

    fn canonical_value(&self, implementation_version: &str) -> Value {
        let mut parameters = self.parameters.clone();
        parameters.remove("implementation_version");
        let mut fields = Map::new();
        fields.insert("feature_id".to_owned(), json!(self.feature_id));
        fields.insert("kind".to_owned(), json!(self.kind));
        fields.insert("dtype".to_owned(), json!(self.dtype));
        fields.insert("description".to_owned(), json!(self.description));
        fields.insert("dependencies".to_owned(), json!(self.dependencies));
        fields.insert("availability".to_owned(), json!(self.availability));
        fields.insert("missing_policy".to_owned(), json!(self.missing_policy));
        fields.insert(
            "supported_resolutions".to_owned(),
            json!(self.supported_resolutions),
        );
        fields.insert(
            "required_historical_window".to_owned(),
            json!(self.historical_window),
        );
        fields.insert(
            "implementation_version".to_owned(),
            json!(implementation_version),
        );
        fields.insert("parameters".to_owned(), Value::Object(parameters));
        Value::Object(fields)
    }
}

fn number(value: f64) -> Option<Value> {
    Number::from_f64(value).map(Value::Number)
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    if sorted.len().is_multiple_of(2) {
        (sorted[sorted.len() / 2 - 1] + sorted[sorted.len() / 2]) / 2.0
    } else {
        sorted[sorted.len() / 2]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn repository_path(path: &str) -> String {
        format!("{}/../../{path}", env!("CARGO_MANIFEST_DIR"))
    }

    #[test]
    fn matches_shared_python_feature_golden_fixture_and_schema_hash() {
        let registry =
            FeatureRegistry::from_path(repository_path("configs/features/default.json")).unwrap();
        let fixture: Value =
            serde_json::from_str(include_str!("../../../configs/features/golden-parity.json"))
                .unwrap();
        assert_eq!(
            registry.schema_hash().unwrap(),
            fixture["schema_hash"].as_str().unwrap()
        );

        let timestamp = DateTime::parse_from_rfc3339(fixture["target_timestamp"].as_str().unwrap())
            .unwrap()
            .with_timezone(&Utc);
        let start = fixture["history_start"].as_i64().unwrap();
        let length = fixture["history_length"].as_u64().unwrap() as usize;
        let history = (0..length)
            .map(|index| (start + index as i64) as f64)
            .collect::<Vec<_>>();
        let station_metadata =
            serde_json::from_value::<BTreeMap<String, Value>>(fixture["station_metadata"].clone())
                .unwrap();
        let holiday_dates = fixture["holiday_dates"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_str().unwrap().to_owned())
            .collect::<HashSet<_>>();
        let result = registry
            .compute(
                timestamp,
                fixture["timezone"].as_str().unwrap(),
                &history,
                fixture["temporal_resolution"].as_str().unwrap(),
                &station_metadata,
                Some(&holiday_dates),
            )
            .unwrap();

        for (feature_id, expected) in fixture["expected"].as_object().unwrap() {
            let actual = &result[feature_id];
            if let Some(expected) = expected.as_f64() {
                let actual = actual.as_f64().unwrap();
                assert!(
                    (actual - expected).abs() < 1e-12,
                    "{feature_id}: got {actual}, expected {expected}"
                );
            } else {
                assert_eq!(actual, expected, "{feature_id}");
            }
        }
    }
}
