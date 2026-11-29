# Data contracts

## Canonical weather observations

`normalize-weather` emits CSV rows with station and Climate IDs, coordinates, source-local datetime, the explicit fixed UTC offset, a UTC timestamp, the ten available numeric weather measurements, each source flag, and the free-text weather description. The companion quality JSON records schema version, input/output hashes, row counts, missing-value counts, station identity, offset, and ECCC attribution. Blank ECCC measurements remain blank. Rows with invalid time, metadata, numeric values, or duplicate `(Climate ID, timestamp_utc)` keys are rejected and counted. The operator must confirm the fixed LST offset applicable to the station and source period. This observation contract does not claim to represent archived weather forecasts.

## Canonical demand CSV, version 1

UTF-8 CSV with a header and the following columns:

| Field                 | Type                                              | Meaning                                                                               |
| --------------------- | ------------------------------------------------- | ------------------------------------------------------------------------------------- |
| `timestamp`           | ISO 8601 with offset                              | Start instant of the aggregation interval                                             |
| `location_id`         | string                                            | Station, district, or network identifier                                              |
| `target`              | string                                            | `departures`, `arrivals`, `total_activity`, or signed `net_flow`                      |
| `value`               | finite number                                     | Recorded activity in the interval; counts are nonnegative, net flow can be negative   |
| `temporal_resolution` | interval string, optional for hand-authored files | `15m`, `30m`, `1h`, `1d`, `1w`; omitted values are treated as fixed elapsed intervals |
| `timezone`            | IANA zone, optional for hand-authored files       | Calendar timezone used to define local day/week boundaries; defaults to UTC           |

Rows are unique by `(timestamp, location_id, target)`. UTC offsets are normalized to UTC internally. Model and backtest operations require each location/target series to be sorted, regular, and gap-free. Calendar daily/weekly rows are checked against the named IANA timezone, so 23/25-hour daily elapsed periods across daylight-saving changes remain valid local calendar days. The validator reports gaps and does not impute them.

## Normalized Parquet output, current Rust adapter

The Rust command currently accepts the canonical demand CSV and writes the same six logical fields with `timestamp` normalized to an RFC 3339 UTC string and rows sorted by timestamp, location, and target. Invalid rows and duplicate keys are counted and excluded. Series-level gaps or inconsistent resolution/timezone metadata are reported but retained; consumers must use the quality report and must not interpret the output as gap-free when those warnings are present. The converter does not yet partition files or serve as the downstream input for Python feature and forecast commands.

## Forecast JSON, version 1.0.0

Forecast result artifacts contain `schema_version`, model identifier, source path, SHA-256 of the canonical input file, model configuration, UTC creation time, and forecast points. Each point contains `location_id`, `target`, `forecast_origin`, `target_timestamp`, integer `horizon`, and `point_prediction`. Quantiles and intervals are omitted because the included baselines do not provide calibrated uncertainty.

## Evaluation JSON, version 1.0.0

Each location and target includes pooled MAE, RMSE, WAPE, MASE, evaluated point count, and fold-level train/validation date ranges with predictions and actuals. Hierarchical evaluation rows additionally identify `spatial_resolution` and `hierarchy_method`; their fold records include evaluated target timestamps. The artifact includes the canonical input SHA-256 and backtest configuration to support cohort checks. Hierarchical artifacts also include the mapping-file hash. A metric can be `null` where its denominator is zero. These outputs do not yet have dataset-version IDs; provenance is limited to input hashes until immutable dataset manifests are connected to evaluation runs.
