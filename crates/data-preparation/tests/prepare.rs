use data_preparation::prepare_demand_csv;
use polars::prelude::{ParquetReader, SerReader};
use serde_json::Value;
use std::fs::{self, File};
use std::io::Write;

#[test]
fn normalizes_and_validates_canonical_demand_without_zero_filling() {
    let directory = tempfile::tempdir().unwrap();
    let input = directory.path().join("demand.csv");
    let output = directory.path().join("normalized.parquet");
    let report = directory.path().join("quality.json");
    fs::write(
        &input,
        concat!(
            "timestamp,location_id,target,value,temporal_resolution,timezone\n",
            "2024-11-03T01:15:00-04:00,A,departures,3,1h,America/Montreal\n",
            "2024-11-03T05:15:00Z,A,departures,3,1h,America/Montreal\n",
            "2024-11-03T01:15:00-05:00,A,departures,2,1h,America/Montreal\n",
            "not-a-time,A,departures,1,1h,America/Montreal\n",
            "2024-11-03T02:15:00-05:00,A,departures,-1,1h,America/Montreal\n",
        ),
    )
    .unwrap();

    let summary = prepare_demand_csv(&input, &output, &report, false).unwrap();
    assert_eq!(summary.input_rows, 5);
    assert_eq!(summary.output_rows, 2);
    assert_eq!(summary.invalid_rows, 2);
    assert_eq!(summary.duplicate_rows, 1);

    let parquet = ParquetReader::new(File::open(&output).unwrap())
        .finish()
        .unwrap();
    assert_eq!(parquet.height(), 2);
    let normalized_timestamps = parquet.column("timestamp").unwrap().str().unwrap();
    assert_eq!(normalized_timestamps.get(0), Some("2024-11-03T05:15:00Z"));
    assert_eq!(normalized_timestamps.get(1), Some("2024-11-03T06:15:00Z"));

    let quality: Value = serde_json::from_slice(&fs::read(&report).unwrap()).unwrap();
    assert_eq!(quality["status"], "completed_with_quality_issues");
    assert_eq!(
        quality["issue_counts"]["duplicate_location_target_timestamp"],
        1
    );
    assert_eq!(quality["issue_counts"]["invalid_or_missing_timestamp"], 1);
    assert_eq!(quality["issue_counts"]["negative_count_target"], 1);
}

#[test]
fn refuses_to_replace_existing_outputs_without_explicit_overwrite() {
    let directory = tempfile::tempdir().unwrap();
    let input = directory.path().join("demand.csv");
    let output = directory.path().join("normalized.parquet");
    let report = directory.path().join("quality.json");
    let mut source = File::create(&input).unwrap();
    writeln!(source, "timestamp,location_id,target,value").unwrap();
    writeln!(source, "2024-01-01T00:00:00Z,A,departures,1").unwrap();
    fs::write(&output, b"existing parquet").unwrap();
    fs::write(&report, b"existing report").unwrap();

    assert!(prepare_demand_csv(&input, &output, &report, false).is_err());
    assert_eq!(fs::read(&output).unwrap(), b"existing parquet");
    assert_eq!(fs::read(&report).unwrap(), b"existing report");
}

#[test]
fn reports_missing_intervals_and_respects_local_daily_boundaries_across_dst() {
    let directory = tempfile::tempdir().unwrap();
    let input = directory.path().join("demand.csv");
    let output = directory.path().join("normalized.parquet");
    let report = directory.path().join("quality.json");
    fs::write(
        &input,
        concat!(
            "timestamp,location_id,target,value,temporal_resolution,timezone\n",
            "2024-03-09T05:00:00Z,daily,departures,1,1d,America/Montreal\n",
            "2024-03-10T05:00:00Z,daily,departures,2,1d,America/Montreal\n",
            "2024-03-11T04:00:00Z,daily,departures,3,1d,America/Montreal\n",
            "2024-03-09T10:00:00Z,hourly,departures,1,1h,America/Montreal\n",
            "2024-03-09T12:00:00Z,hourly,departures,1,1h,America/Montreal\n",
        ),
    )
    .unwrap();

    let summary = prepare_demand_csv(&input, &output, &report, false).unwrap();
    assert_eq!(summary.output_rows, 5);
    assert_eq!(
        summary
            .series_issue_counts
            .get("irregular_or_missing_interval"),
        Some(&1)
    );

    let quality: Value = serde_json::from_slice(&fs::read(&report).unwrap()).unwrap();
    assert_eq!(
        quality["series_issue_counts"]["irregular_or_missing_interval"],
        1
    );
    assert_eq!(quality["status"], "completed_with_quality_issues");
}
