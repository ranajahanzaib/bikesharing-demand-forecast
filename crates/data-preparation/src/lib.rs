use chrono::{DateTime, Datelike, Days, FixedOffset, NaiveDate, SecondsFormat, TimeZone, Utc};
use chrono_tz::Tz;
use polars::prelude::*;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::error::Error;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

type PrepResult<T> = Result<T, Box<dyn Error>>;

#[derive(Debug)]
struct DemandRow {
    timestamp: DateTime<Utc>,
    location_id: String,
    target: String,
    value: f64,
    temporal_resolution: String,
    timezone: String,
}

#[derive(Debug)]
pub struct PreparationSummary {
    pub input_rows: usize,
    pub output_rows: usize,
    pub invalid_rows: usize,
    pub duplicate_rows: usize,
    pub issue_counts: HashMap<String, usize>,
    pub series_issue_counts: HashMap<String, usize>,
    pub input_sha256: String,
}

/// Normalize canonical demand CSV to a sorted Parquet artifact and write a quality report.
///
/// The current adapter deliberately accepts already-aggregated demand observations. It does
/// not infer station mappings or manufacture zero-demand intervals.
pub fn prepare_demand_csv(
    input: impl AsRef<Path>,
    output: impl AsRef<Path>,
    report: impl AsRef<Path>,
    overwrite: bool,
) -> PrepResult<PreparationSummary> {
    let input = input.as_ref();
    let output = output.as_ref();
    let report = report.as_ref();
    if output == report || input == output || input == report {
        return Err("input, Parquet output, and quality report must use separate paths".into());
    }
    if !overwrite && (output.exists() || report.exists()) {
        return Err(
            "refusing to overwrite an existing Parquet output or quality report; pass --overwrite"
                .into(),
        );
    }
    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent)?;
    }
    if let Some(parent) = report.parent() {
        fs::create_dir_all(parent)?;
    }

    let input_string = input.to_string_lossy();
    let lazy = LazyCsvReader::new(input_string.as_ref().into())
        .with_has_header(true)
        .with_low_memory(true)
        .with_infer_schema_length(None)
        .finish()?;
    let schema = lazy.clone().collect_schema()?;
    for name in ["timestamp", "location_id", "target", "value"] {
        if schema.get(name).is_none() {
            return Err(format!("input is missing required canonical column {name:?}").into());
        }
    }

    let mut selected = vec![
        col("timestamp").cast(DataType::String).alias("timestamp"),
        col("location_id")
            .cast(DataType::String)
            .alias("location_id"),
        col("target").cast(DataType::String).alias("target"),
        col("value").cast(DataType::String).alias("value"),
    ];
    selected.push(if schema.get("temporal_resolution").is_some() {
        col("temporal_resolution")
            .cast(DataType::String)
            .alias("temporal_resolution")
    } else {
        lit("fixed").alias("temporal_resolution")
    });
    selected.push(if schema.get("timezone").is_some() {
        col("timezone").cast(DataType::String).alias("timezone")
    } else {
        lit("UTC").alias("timezone")
    });
    let frame = lazy.select(selected).collect()?;

    let timestamps = frame.column("timestamp")?.str()?;
    let locations = frame.column("location_id")?.str()?;
    let targets = frame.column("target")?.str()?;
    let values = frame.column("value")?.str()?;
    let resolutions = frame.column("temporal_resolution")?.str()?;
    let timezones = frame.column("timezone")?.str()?;
    let mut rows = Vec::with_capacity(frame.height());
    let mut issue_counts = HashMap::<String, usize>::new();

    for index in 0..frame.height() {
        let timestamp = match timestamps.get(index).and_then(parse_timestamp) {
            Some(value) => value,
            None => {
                increment(&mut issue_counts, "invalid_or_missing_timestamp");
                continue;
            }
        };
        let location_id = match locations
            .get(index)
            .map(str::trim)
            .filter(|value| !value.is_empty())
        {
            Some(value) => value.to_owned(),
            None => {
                increment(&mut issue_counts, "empty_location_id");
                continue;
            }
        };
        let target = match targets.get(index).map(str::trim) {
            Some(value)
                if matches!(
                    value,
                    "departures" | "arrivals" | "total_activity" | "net_flow"
                ) =>
            {
                value.to_owned()
            }
            _ => {
                increment(&mut issue_counts, "invalid_or_missing_target");
                continue;
            }
        };
        let value = match values
            .get(index)
            .and_then(|raw| raw.trim().parse::<f64>().ok())
        {
            Some(value) if value.is_finite() => value,
            _ => {
                increment(&mut issue_counts, "invalid_or_missing_value");
                continue;
            }
        };
        if target != "net_flow" && value < 0.0 {
            increment(&mut issue_counts, "negative_count_target");
            continue;
        }
        let temporal_resolution = resolutions.get(index).unwrap_or("fixed").trim().to_owned();
        if !matches!(
            temporal_resolution.as_str(),
            "fixed" | "15m" | "30m" | "1h" | "1d" | "1w"
        ) {
            increment(&mut issue_counts, "invalid_temporal_resolution");
            continue;
        }
        let timezone = timezones.get(index).unwrap_or("UTC").trim().to_owned();
        if timezone.parse::<Tz>().is_err() {
            increment(&mut issue_counts, "invalid_iana_timezone");
            continue;
        }
        rows.push(DemandRow {
            timestamp,
            location_id,
            target,
            value,
            temporal_resolution,
            timezone,
        });
    }

    rows.sort_by(|left, right| {
        left.timestamp
            .cmp(&right.timestamp)
            .then_with(|| left.location_id.cmp(&right.location_id))
            .then_with(|| left.target.cmp(&right.target))
    });
    let mut unique = Vec::with_capacity(rows.len());
    let mut seen = HashSet::with_capacity(rows.len());
    for row in rows {
        let key = (row.timestamp, row.location_id.clone(), row.target.clone());
        if !seen.insert(key) {
            increment(&mut issue_counts, "duplicate_location_target_timestamp");
        } else {
            unique.push(row);
        }
    }
    if unique.is_empty() {
        return Err("no valid demand rows remain after validation".into());
    }
    let series_issue_counts = inspect_series(&unique);

    let input_sha256 = sha256_file(input)?;
    let input_rows = frame.height();
    let output_rows = unique.len();
    let duplicate_rows = issue_counts
        .get("duplicate_location_target_timestamp")
        .copied()
        .unwrap_or(0);
    let invalid_rows = issue_counts.values().sum::<usize>() - duplicate_rows;
    let timestamps = unique
        .iter()
        .map(|row| row.timestamp.to_rfc3339_opts(SecondsFormat::AutoSi, true))
        .collect::<Vec<_>>();
    let location_ids = unique
        .iter()
        .map(|row| row.location_id.clone())
        .collect::<Vec<_>>();
    let targets = unique
        .iter()
        .map(|row| row.target.clone())
        .collect::<Vec<_>>();
    let values = unique.iter().map(|row| row.value).collect::<Vec<_>>();
    let resolutions = unique
        .iter()
        .map(|row| row.temporal_resolution.clone())
        .collect::<Vec<_>>();
    let timezones = unique
        .iter()
        .map(|row| row.timezone.clone())
        .collect::<Vec<_>>();
    let mut normalized = DataFrame::new(
        unique.len(),
        vec![
            Series::new("timestamp".into(), timestamps).into(),
            Series::new("location_id".into(), location_ids).into(),
            Series::new("target".into(), targets).into(),
            Series::new("value".into(), values).into(),
            Series::new("temporal_resolution".into(), resolutions).into(),
            Series::new("timezone".into(), timezones).into(),
        ],
    )?;
    let parquet_temp = temporary_path(output);
    let parquet_file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&parquet_temp)?;
    if let Err(error) = ParquetWriter::new(parquet_file).finish(&mut normalized) {
        let _ = fs::remove_file(&parquet_temp);
        return Err(error.into());
    }

    let summary = PreparationSummary {
        input_rows,
        output_rows,
        invalid_rows,
        duplicate_rows,
        issue_counts,
        series_issue_counts,
        input_sha256,
    };
    let report_payload = json!({
        "schema_version": "1.0.0",
        "report_type": "data_quality",
        "input": input.to_string_lossy(),
        "output": output.to_string_lossy(),
        "input_sha256": summary.input_sha256,
        "input_rows": summary.input_rows,
        "output_rows": summary.output_rows,
        "invalid_rows": summary.invalid_rows,
        "duplicate_rows": summary.duplicate_rows,
        "issue_counts": summary.issue_counts,
        "series_issue_counts": summary.series_issue_counts,
        "status": if summary.invalid_rows == 0 && summary.duplicate_rows == 0 && summary.series_issue_counts.is_empty() {
            "valid"
        } else {
            "completed_with_quality_issues"
        }
    });
    let report_temp = temporary_path(report);
    write_json_file(&report_temp, &report_payload)?;
    publish(&parquet_temp, output, overwrite)?;
    if let Err(error) = publish(&report_temp, report, overwrite) {
        let _ = fs::remove_file(output);
        let _ = fs::remove_file(&parquet_temp);
        let _ = fs::remove_file(&report_temp);
        return Err(error);
    }
    Ok(summary)
}

fn parse_timestamp(raw: &str) -> Option<DateTime<Utc>> {
    DateTime::<FixedOffset>::parse_from_rfc3339(raw)
        .ok()
        .map(|value| value.with_timezone(&Utc))
}

fn inspect_series(rows: &[DemandRow]) -> HashMap<String, usize> {
    let mut groups = BTreeMap::<(&str, &str), Vec<&DemandRow>>::new();
    for row in rows {
        groups
            .entry((&row.location_id, &row.target))
            .or_default()
            .push(row);
    }
    let mut issues = HashMap::new();
    for series in groups.values_mut() {
        series.sort_by_key(|row| row.timestamp);
        let first = series[0];
        if series
            .iter()
            .any(|row| row.temporal_resolution != first.temporal_resolution)
        {
            increment(&mut issues, "inconsistent_series_resolution");
        }
        if series.iter().any(|row| row.timezone != first.timezone) {
            increment(&mut issues, "inconsistent_series_timezone");
        }
        let zone = match first.timezone.parse::<Tz>() {
            Ok(zone) => zone,
            Err(_) => continue,
        };
        let mut fixed_interval = None;
        for pair in series.windows(2) {
            let previous = pair[0];
            let current = pair[1];
            let expected = match first.temporal_resolution.as_str() {
                "15m" => Some(previous.timestamp + chrono::Duration::minutes(15)),
                "30m" => Some(previous.timestamp + chrono::Duration::minutes(30)),
                "1h" => Some(previous.timestamp + chrono::Duration::hours(1)),
                "1d" | "1w" => {
                    let previous_local = previous.timestamp.with_timezone(&zone);
                    let days = if first.temporal_resolution == "1d" {
                        1
                    } else {
                        7
                    };
                    let next_date = previous_local
                        .date_naive()
                        .checked_add_days(Days::new(days));
                    next_date.and_then(|date: NaiveDate| {
                        let local_midnight = zone
                            .with_ymd_and_hms(date.year(), date.month(), date.day(), 0, 0, 0)
                            .single()?;
                        Some(local_midnight.with_timezone(&Utc))
                    })
                }
                _ => {
                    let interval =
                        *fixed_interval.get_or_insert(current.timestamp - previous.timestamp);
                    Some(previous.timestamp + interval)
                }
            };
            if expected != Some(current.timestamp) {
                increment(&mut issues, "irregular_or_missing_interval");
            }
        }
    }
    issues
}

fn increment(counts: &mut HashMap<String, usize>, issue: &str) {
    *counts.entry(issue.to_owned()).or_default() += 1;
}

fn sha256_file(path: &Path) -> PrepResult<String> {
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

fn write_json_file(path: &Path, payload: &Value) -> PrepResult<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    serde_json::to_writer_pretty(&mut file, payload)?;
    file.write_all(b"\n")?;
    file.sync_all()?;
    Ok(())
}

fn publish(staging: &Path, destination: &Path, overwrite: bool) -> PrepResult<()> {
    if let Some(parent) = destination.parent() {
        fs::create_dir_all(parent)?;
    }
    if overwrite {
        fs::rename(staging, destination)?;
    } else {
        fs::hard_link(staging, destination)?;
        fs::remove_file(staging)?;
    }
    Ok(())
}
