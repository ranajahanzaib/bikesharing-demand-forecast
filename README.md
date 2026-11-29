# Bikesharing Demand Forecast

**Understanding urban mobility before it happens.**

Bikesharing Demand Forecast is an open-source forecasting and evaluation platform designed for reproducible municipal bike-share demand analysis. It features a streaming Go ingestion service, a high-performance Rust/Polars data-validation pipeline, a leakage-safe Python feature registry, multi-model statistical and machine learning engines (including Ridge, LightGBM, XGBoost, and CatBoost), Rust batch inference, hierarchical network aggregation, and a local research workbench for evaluating backtests and forecasts.

![Bikesharing Demand Forecast Research Workbench](docs/screenshots/overview.png)

> **Research status:** This project provides a local forecasting and evaluation workflow. It does not include a bundled proprietary BIXI dataset, pre-trained model weights, or a hosted cloud service. All results are computed locally from user-supplied or generated data. See [project scope](docs/project-scope.md) and [limitations](docs/limitations.md).

---

## Key Features

- **Multi-Model Forecasting Engine:** Transparent statistical baselines (Last Value, Historical Mean, Seasonal Naive, Moving Average, Exponential Smoothing, Holt Linear, Additive Holt-Winters, and SARIMA) alongside regularized linear regression and tree ensembles (LightGBM, XGBoost, CPU CatBoost).
- **High-Throughput Rust Pipeline:** Polars-backed preparation tool validates canonical demand CSVs into normalized Parquet with strict UTC ordering, duplicate detection, interval quality scoring, and cryptographic source checksums.
- **Leakage-Safe Feature Engineering:** Versioned feature registry generating calendar, cyclic (sin/cos), lag, rolling window, exponentially weighted, and trend features strictly evaluated prior to forecast origins.
- **Cross-Language Rust Inference:** Batch runtime CLI executing portable linear models and tree artifacts directly against Parquet data without Python runtime dependencies.
- **Strict Temporal Validation:** Expanding-window rolling-origin backtesting ensuring zero lookahead leakage, evaluating MAE, RMSE, median absolute error, WAPE, MASE, RMSSE, bias, and Poisson deviance.
- **Hierarchical Network Aggregation:** Station-to-district-to-city bottom-up reconciliation and proportional top-down allocation with effective-dated membership intervals.
- **Local Research Workbench:** Responsive browser workbench served over loopback, rendering interactive observed-vs-predicted charts, fold chronology timelines, matched cohort comparisons, and CSV export.

---

## Visual Tour & Interface Showcase

### Terminal Pipeline Workflow

The forecasting engine provides end-to-end command-line workflows across Go, Rust, and Python:

![Bikesharing Demand Forecast CLI Pipeline](docs/screenshots/cli-demo.svg)

### Full Research Dashboard

The local research workbench connects directly to `data/results/` to visualize measured evaluations without transmitting any data over the network:

![Full Research Dashboard](docs/screenshots/dashboard.png)

### Chronological Rolling-Origin Backtesting

Rolling-origin evaluation plots observed departures against forward-looking model predictions across expanding training folds:

![Rolling-Origin Evaluation](docs/screenshots/feature-01-evaluation.png)

### Hierarchical Network Aggregation

Station-level forecasts reconcile cleanly into municipal districts and citywide network totals:

![Hierarchical Network Evaluation](docs/screenshots/feature-02-hierarchical.png)

### Machine Learning Model Comparison

Directly compare Ridge, LightGBM, XGBoost, and CatBoost models on identical evaluation cohorts:

![Machine Learning Model Comparison](docs/screenshots/feature-03-ml-models.png)

### Forecast Points & CSV Export

Inspect latest point forecasts with timestamp, origin, horizon, and export formatted CSV reports:

![Forecast Points Table](docs/screenshots/feature-04-forecast-points.png)

---

## Quick Start

### Prerequisites

- **Python 3.11+** with virtual environment (`.venv`)
- **Go 1.22+**
- **Rust stable toolchain** (with Cargo)
- **Node.js 18+** (for syntax linting)

### Installation

```bash
# Clone the repository
git clone https://github.com/ranajahanzaib/bikesharing-demand-forecast.git
cd bikesharing-demand-forecast

# Create virtual environment and install Python dependencies
uv venv .venv --python 3.12
source .venv/bin/activate
uv pip install -e .

# Run all linters and test suites
make check
```

---

## End-to-End Pipeline Workflow

### 1. Trip Ingestion & Aggregation

Download operator trip archives and aggregate individual trips into canonical demand intervals:

```bash
# Download and inspect archive (BIXI open-data example)
go run ./services/ingestion download \
  -url '<official-download-url>' -output data/raw/bixi.zip \
  -dataset bixi-trip-history -license 'Open Data'
go run ./services/ingestion extract -archive data/raw/bixi.zip \
  -output-dir data/raw/bixi-extracted -dataset bixi-trip-history

# Aggregate raw trips to hourly canonical demand
python3 -m bikeshare_forecast aggregate data/raw/bixi-extracted/trips.csv data/processed/departures.csv \
  --timestamp-column start_date --location-column start_station_code \
  --resolution 1h --timezone America/Montreal

# Validate canonical schema and interval continuity
python3 -m bikeshare_forecast validate data/processed/departures.csv
```

### 2. Rust Parquet Preparation & Quality Audit

Normalize demand CSVs into Parquet with strict UTC validation and interval quality scoring:

```bash
make prepare-rust \
  RUST_DEMAND=data/processed/departures.csv \
  RUST_PARQUET=data/normalized/departures.parquet \
  RUST_QUALITY=data/results/departures-quality.json
```

### 3. Feature Engineering

Generate origin-safe supervised feature rows according to the feature registry configuration:

```bash
python3 -m bikeshare_forecast features data/processed/departures.csv data/results/features.json \
  --config configs/features/default.json
```

### 4. Model Training

Train portable linear regression and tree models with chronological holdout splits:

```bash
# Regularized Ridge regression
python3 -m bikeshare_forecast train-linear data/results/features.json data/results/linear-model.json --holdout-size 24

# LightGBM Poisson / RMSE boosted trees
python3 -m bikeshare_forecast train-lightgbm data/results/features.json data/results/lightgbm-model.json --holdout-size 24

# XGBoost histogram boosted trees
python3 -m bikeshare_forecast train-xgboost data/results/features.json data/results/xgboost-model.json --holdout-size 24

# Symmetric CPU CatBoost regression
python3 -m bikeshare_forecast train-catboost data/results/features.json data/results/catboost-model.json --holdout-size 24
```

### 5. Rolling-Origin Backtesting

Evaluate models across expanding chronological validation windows:

```bash
# Statistical baselines
python3 -m bikeshare_forecast backtest data/processed/departures.csv data/results/backtest-seasonal-naive.json \
  --model seasonal_naive --season-length 168 --horizon 24 --folds 5 --min-train-size 336
python3 -m bikeshare_forecast backtest data/processed/departures.csv data/results/backtest-historical-mean.json \
  --model historical_mean --horizon 24 --folds 5 --min-train-size 336
python3 -m bikeshare_forecast backtest data/processed/departures.csv data/results/backtest-holt-winters.json \
  --model holt_winters_additive --season-length 24 --horizon 24 --folds 5 --min-train-size 336 --alpha 0.2 --beta 0.05 --gamma 0.1

# Machine learning backtests (refits per origin)
python3 -m bikeshare_forecast backtest-linear data/processed/departures.csv data/results/backtest-linear.json --folds 5 --min-train-size 336
python3 -m bikeshare_forecast backtest-lightgbm data/processed/departures.csv data/results/backtest-lightgbm.json --folds 5 --min-train-size 336
python3 -m bikeshare_forecast backtest-xgboost data/processed/departures.csv data/results/backtest-xgboost.json --folds 5 --min-train-size 336
python3 -m bikeshare_forecast backtest-catboost data/processed/departures.csv data/results/backtest-catboost.json --folds 5 --min-train-size 336
```

### 6. Forecast Generation

Generate forward-looking forecasts with point estimates:

```bash
# Baseline seasonal-naive forecast
python3 -m bikeshare_forecast forecast data/processed/departures.csv data/results/forecast.json \
  --model seasonal_naive --season-length 168 --horizon 24

# Supervised linear forecast
python3 -m bikeshare_forecast forecast-linear data/processed/departures.csv data/results/linear-model.json data/results/linear-forecast.json

# Hierarchical forecast (station, district, and city network)
python3 -m bikeshare_forecast forecast-hierarchy data/processed/departures.csv data/processed/station-districts.csv \
  data/results/hierarchical-forecast.json --model seasonal_naive --season-length 168 --horizon 24

# Rust native batch inference from Parquet
make forecast-rust \
  RUST_PARQUET=data/normalized/departures.parquet \
  RUST_MODEL=data/results/linear-model.json \
  RUST_FEATURES=configs/features/default.json \
  RUST_FORECAST=data/results/rust-forecast.json
```

### 7. Launch Local Research Workbench

```bash
make dev
```

Open [http://localhost:8080/](http://localhost:8080/) in your browser. The Go web server binds strictly to the loopback interface (`127.0.0.1:8080`), automatically indexing all JSON evaluation and forecast artifacts in `data/results/`.

---

## Historical Weather Integration (ECCC)

Download hourly meteorological observations from Environment and Climate Change Canada (ECCC) and normalize timestamps to canonical series:

```bash
# Download historical hourly observations
go run ./services/ingestion weather-hourly -station-id 5415 -year 2024 -month 1 -output data/raw/eccc-2024-01.csv

# Normalize timestamps to fixed standard time offset (-05:00 for Montreal)
python3 -m bikeshare_forecast normalize-weather data/raw/eccc-2024-01.csv \
  data/processed/weather-2024-01.csv data/processed/weather-2024-01-quality.json \
  --station-id 5415 --utc-offset -05:00
```

---

## Methodology & Verification Standards

1. **Target Definitions:**
   - **Departures:** Recorded trips starting in the interval (fulfilled departure demand).
   - **Arrivals:** Recorded trips ending in the interval.
   - **Total Activity:** Sum of departures and arrivals.
   - **Net Flow:** `Arrivals − Departures` (positive = station accumulation, negative = depletion).
2. **Strict Chronology:** Training observations strictly precede the forecast origin. Folds expand forward in time; no future or current-interval data leaks into features or training windows.
3. **Metric Formulas:** Evaluates MAE, RMSE, Median Absolute Error, WAPE, MASE (scaled against naive seasonal differences), RMSSE, mean bias, and Poisson deviance.
4. **Matched Cohort Comparison:** Models are only ranked against one another if their evaluation windows, locations, horizons, targets, and row counts strictly match.

---

## Repository Structure

```text
├── apps/
│   └── web/                   # Research workbench frontend (HTML, CSS, vanilla JS)
├── configs/
│   └── features/              # Versioned feature registries (default.json, golden-parity.json)
├── crates/
│   ├── data-preparation/      # Rust CLI + library for CSV -> Parquet validation
│   ├── feature-engine/        # Rust cross-language feature extraction engine
│   └── model-runtime/         # Rust batch inference runtime for Linear & Boosted trees
├── data/
│   ├── normalized/            # Prepared Parquet archives
│   ├── processed/             # Canonical demand and membership CSVs
│   └── results/               # Versioned backtest, forecast, and quality JSON artifacts
├── docs/
│   ├── screenshots/           # Genuine visual showcases and interface captures
│   ├── architecture.md        # System architecture and data contracts
│   ├── datasets.md            # Data source schemas and ingestion specs
│   ├── hierarchical-forecasting.md
│   └── temporal-validation.md # Rolling-origin validation methodology
├── python/
│   ├── bikeshare_forecast/    # Core Python forecasting engine
│   └── tests/                 # Unit and integration test suite
├── services/
│   ├── api/                   # Loopback Go API server for workbench and artifacts
│   └── ingestion/             # Go CLI for streamed BIXI and ECCC downloads
├── Makefile                   # Developer task automation
└── pyproject.toml             # Python packaging and dependency specifications
```

---

## Testing & Quality Assurance

Run the unified cross-language check target:

```bash
make check
```

`make check` executes:

- Python bytecode compilation (`compileall`) and linting
- JavaScript syntax audit (`node --check`)
- Go formatting (`gofmt`) and static analysis (`go vet`)
- Rust formatting (`cargo fmt --check`) and linter (`cargo clippy -- -D warnings`)
- 38 Python unit and integration tests (`unittest`)
- Go services test suite (`go test ./services/...`)
- Rust workspace test suite across all crates (`cargo test --workspace`)

---

## Community and Security

- **Contributing:** See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidelines and branch conventions.
- **Code of Conduct:** Review the [Code of Conduct](CODE_OF_CONDUCT.md).
- **Security Policy:** For vulnerability reporting, see [SECURITY.md](.github/SECURITY.md).

---

## License & Custom Work

[![Hire me](https://img.shields.io/badge/Open%20to%20work-work%40withrana.com-brightgreen)](mailto:work@withrana.com) [![LinkedIn](https://img.shields.io/badge/LinkedIn-workwithrana-0A66C2?style=flat&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/workwithrana)
[![Upwork](https://img.shields.io/badge/Upwork-Hire%20Me-14A800?style=flat&logo=upwork&logoColor=white)](https://www.upwork.com/freelancers/~01bbcf6edb91a8df5f)
[![Contra](https://img.shields.io/badge/Contra-Hire%20Me-000000?style=flat)](https://contra.com/ranajahanzaib/)

**License:** MIT, see [LICENSE](LICENSE). Free for personal, academic, and commercial use.

**Author:** Rana Jahanzaib

**Need this built for your stack?** Email me what you're working on: work@withrana.com
