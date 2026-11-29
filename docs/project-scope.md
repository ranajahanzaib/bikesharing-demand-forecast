# Project scope

Bikesharing Demand Forecast is an open-source research foundation for reproducible bike-share demand analysis. It currently provides a local data-to-results workflow. It is not a hosted forecasting platform, and published examples do not include a bundled trip dataset or empirical performance claims.

## Available capabilities

- Download explicitly selected source files with a transfer limit, SHA-256 checksum, immutable raw-file handling, and a provenance manifest.
- Inspect CSV headers and ZIP archive members, aggregate mapped trip records, and validate canonical demand observations.
- Normalize canonical demand CSV to sorted Parquet with a Rust/Polars quality report, including UTC conversion and interval-continuity checks.
- Compute shared calendar, holiday, lag, rolling, EWM, trend, and station features in Rust with schema hashes checked against the Python registry.
- Run the portable Ridge coefficient artifact through a one-step Rust batch inference CLI over normalized Parquet.
- Forecast departures, arrivals, total activity, or signed net flow at supported temporal resolutions.
- Produce bottom-up and top-down station, effective-dated district, and city point forecasts from aligned station histories; evaluate both methods on rolling origins.
- Generate forecasts and expanding-window rolling-origin evaluations with nine statistical baselines, including SARIMA.
- Generate versioned, origin-safe feature artifacts from a configurable feature registry.
- Fit a standardized global Ridge model, evaluate one-step rolling-origin forecasts, and export portable JSON coefficients.
- View imported forecast and evaluation artifacts in a local browser workbench and export forecast points as CSV.

## Current boundaries

- Python prepares canonical demand CSV; Rust/Polars validates and writes Parquet, and the Rust batch inference CLI can consume that Parquet with portable Ridge coefficients. Preparation still materializes rows in memory; Python feature and forecast commands still consume CSV; the Rust runtime is local batch inference, not a deployed service.
- The main forecast/backtest interface supports nine point-forecast baselines, including per-series SARIMA fit at each forecast origin through statsmodels. SARIMA is computationally heavier and uses explicit CLI order settings with bounded optimizer iterations. Bottom-up and top-down hierarchical point forecasts and rolling-origin evaluation are supported for aligned station series; district evaluation samples can vary when effective membership changes. Global Ridge training/backtesting plus bounded LightGBM, XGBoost, and CPU CatBoost training, holdout, rolling-origin evaluation, and Rust Parquet inference are available as separate workflows. CatBoost uses RMSE and zero-clamps count targets because its Poisson objective is GPU-only. SARIMAX, automated parameter search, prediction intervals, and weather-aware forecasts are not available.
- The Go API serves local artifacts and the browser workbench on loopback. It does not provide authentication, remote access, user jobs, durable orchestration, or production deployment.
- The workbench does not include maps, district aggregation views, station inventories, model registry, experiment tracking, or monitoring.
- No trip dataset is bundled. BIXI schemas, availability, station identifiers, and licenses must be checked for the selected source file.

## Validation

Run `make check` to compile Python, run the Python, Go, and Rust test suites, vet and format Go/Rust code, and check JavaScript syntax. These local checks do not establish performance on real-world data or production readiness. No trip dataset or measured example results are included.

See [limitations](limitations.md), [getting started](getting-started.md), and [temporal validation](temporal-validation.md) for methodology and usage details.
