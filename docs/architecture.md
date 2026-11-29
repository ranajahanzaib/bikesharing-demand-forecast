# Architecture

## Implemented vertical slice

```text
BIXI or another trip CSV
  → Go downloader (stream, checksum, immutable raw path, manifest)
  → Python header inspection and explicit source column mapping
  → interval demand CSV (UTC instants, local calendar metadata)
  ├→ canonical observation validation → baseline/model forecast or rolling-origin evaluation
  │   → versioned JSON result artifact → local browser research viewer
  └→ Rust/Polars validation and UTC normalization → Parquet + data-quality report
      → Rust model runtime (portable Ridge coefficients or numeric LightGBM/XGBoost trees + shared features)
      → one-step forecast JSON → local browser research viewer
```

The Go standard-library downloader handles immutable raw ingestion and provenance, including ECCC hourly CSV acquisition; its ZIP extractor stages archive members and records hashes before publishing an extracted dataset. Python + Polars handle versioned feature-frame transforms; statsmodels supplies the optional per-series SARIMA forecaster, fitted separately at every forecast origin; LightGBM and XGBoost provide bounded supervised training and chronological evaluation, while CatBoost provides bounded CPU RMSE training and symmetric tree export. Python also handles schema inspection, demand preparation, ECCC weather normalization, forecasting, and evaluation. Source column selection stays explicit because BIXI schemas vary. The forecasting code accepts normalized observations and has no BIXI-specific assumptions; weather observations are not joined into it yet.

The Rust preparation command currently consumes the Python canonical demand CSV, normalizes offset timestamps to UTC, validates per-series interval continuity, removes duplicate observation keys, and writes a sorted Parquet file plus a quality report. A Rust batch runtime reads that Parquet and portable Ridge, LightGBM, XGBoost, or CatBoost JSON artifacts, calls the Rust feature-engine library, validates model feature order and schema hashes, and emits one-step forecast JSON compatible with the viewer. A separate parity suite checks the shared versioned feature JSON against Python. The Python feature and forecast commands still read canonical CSV directly; connecting Parquet as their shared analytical input and adding streaming partitioned writes remain open work. The current Rust converter materializes its normalized rows before writing and should therefore be used with bounded inputs.

## Current service boundaries

The Go API serves the local static viewer and validated result artifacts from a filesystem directory. It is bound to loopback only and is not a production service. The Go ingestion CLI supports immutable raw downloads from an explicit URL and a one-month ECCC hourly weather CSV download; Python normalizes ECCC observations with a quality/provenance report. Rust batch inference exists for the portable Ridge artifact, but is not exposed through the API. Durable orchestration, database metadata, object storage, MLflow, observability, and the full Next.js research application are outside the implemented system. The canonical CSV and JSON formats define the current boundary between preparation, forecasting, evaluation, and the viewer.

## Design choices

- UTC is used for internal timestamp comparison; timezone-aware inputs are required.
- An IANA timezone defines aggregation bucket boundaries. Naive or ambiguous source timestamps are rejected.
- Calendar daily/weekly interval metadata preserve local midnight semantics through daylight-saving transitions.
- Missing observations remain missing unless the operator explicitly requests zero fill after checking source coverage.
- Backtesting uses expanding training windows and never shuffles observations.
- Result artifacts include schema version, input hash, model configuration, and creation time; scores and points are computed from supplied observations.
- The Go downloader limits transfers to 2 GiB and refuses to replace an existing raw file or manifest.
