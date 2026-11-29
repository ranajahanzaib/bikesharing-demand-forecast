# Rust inference

## Supported path

The Rust batch runtime executes a portable `regularized_linear`, LightGBM, or XGBoost numeric tree artifact. It reads normalized Parquet from the Rust preparation command, loads the same versioned feature registry used for training, recomputes features through the Rust feature engine, and writes a one-step forecast artifact accepted by the local API and viewer.

```bash
make prepare-rust RUST_DEMAND=data/processed/departures.csv \
  RUST_PARQUET=data/normalized/departures.parquet \
  RUST_QUALITY=data/results/data-quality.json
make forecast-rust RUST_PARQUET=data/normalized/departures.parquet \
  RUST_MODEL=data/results/linear-model.json \
  RUST_FEATURES=configs/features/default.json \
  RUST_FORECAST=data/results/rust-forecast.json
```

To run a LightGBM or XGBoost artifact, set `RUST_MODEL` to its model JSON path. The runtime traverses exported numeric split trees, preserves each backend's split-boundary rule, and applies the recorded identity or exponential prediction transform.

The runtime verifies the model schema, feature-set identifier, feature-schema hash, feature identifiers and ordering, tree structure bounds, and—on Ridge artifacts—coefficient dimensions, finite values, and positive scales. It rejects categorical splits and missing or irregular series rather than silently producing a forecast. Count targets are clipped at zero; signed net flow is not.

## Artifact and runtime boundaries

- Model coefficients and LightGBM/XGBoost numeric tree dumps are plain JSON, never executable serialized objects.
- Feature schema identity must match exactly between model and runtime.
- The runtime currently supports one-step forecasts for one Ridge, LightGBM, or XGBoost model target. It does not support categorical splits.
- Prepared Parquet is currently a single file and is loaded into memory.
- Station metadata is not included in the Parquet demand contract; models requiring station-only features fail clearly when those values cannot be computed.
- This is a local batch CLI, not an authenticated service, registry, or production deployment.

The cross-language golden fixture verifies feature outputs and schema hash. End-to-end Rust runtime tests verify Parquet reading, forecast artifact shape, and rejection of irregular series. Real-data throughput and training/serving parity across full production datasets remain unmeasured.
