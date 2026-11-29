# Getting started

## Requirements

Go 1.26 or newer, Python 3.11 or newer with Polars, statsmodels, LightGBM, and XGBoost, and the stable Rust toolchain. Run `make setup` to install the Python package and its dependencies. Rust preparation also uses Polars.

## Install for development

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e .
bikeshare-forecast --help
```

Alternatively, run `python3 -m bikeshare_forecast --help` from the checkout without installing.

## Prepare observed departures

Select a bounded historical trip archive from the official BIXI portal. Download it into an immutable raw path and inspect its ZIP members:

```bash
go run ./services/ingestion download \
  -url '<official-download-url>' -output data/raw/bixi.zip \
  -dataset bixi-trip-history -license '<source-license-label>'
python3 -m bikeshare_forecast inspect data/raw/bixi.zip
unzip -l data/raw/bixi.zip
```

Extract the chosen CSV locally. Inspect its actual header and map the observed start time and origin station explicitly:

```bash
python3 -m bikeshare_forecast inspect data/raw/trips.csv
python3 -m bikeshare_forecast aggregate data/raw/trips.csv data/processed/departures.csv \
  --timestamp-column '<observed-start-column>' --location-column '<observed-origin-column>' \
  --resolution 1h --timezone America/Montreal
make prepare-rust RUST_DEMAND=data/processed/departures.csv \
  RUST_PARQUET=data/normalized/departures.parquet RUST_QUALITY=data/results/departures-quality.json
```

Absent station intervals remain absent by default. If source coverage is complete for the full period and station scope, `--fill-missing-intervals zero` writes explicit zero counts. Never enable zero fill merely to make a series pass validation.

## Validate, backtest, and forecast

```bash
python3 -m bikeshare_forecast validate data/processed/departures.csv
python3 -m bikeshare_forecast backtest data/processed/departures.csv data/results/backtest.json \
  --model seasonal_naive --season-length 168 --horizon 24 --folds 5
python3 -m bikeshare_forecast features data/processed/departures.csv data/results/features.json
python3 -m bikeshare_forecast train-linear data/results/features.json data/results/linear-model.json --holdout-size 24
python3 -m bikeshare_forecast backtest-linear data/processed/departures.csv data/results/linear-backtest.json --folds 5 --min-train-size 200
python3 -m bikeshare_forecast forecast-linear data/processed/departures.csv data/results/linear-model.json data/results/linear-forecast.json
make forecast-rust RUST_PARQUET=data/normalized/departures.parquet
python3 -m bikeshare_forecast forecast data/processed/departures.csv data/results/forecast.json \
  --model seasonal_naive --season-length 168 --horizon 24
```

Hourly seasonal-naive length 168 compares the same hour and weekday in the previous week. Select horizons, seasonal lengths, and fold counts that fit the temporal resolution and available history. These commands create historical results; they do not imply a deployed live forecast.

The linear workflow needs enough history for the configured lag features. Its training holdout is the most recent distinct timestamps across all locations. `backtest-linear` emits one-step rolling-origin scores and refits the shared model using rows earlier than each origin; `forecast-linear` emits one step and requires the same feature configuration used for training. `backtest-lightgbm` and `backtest-xgboost` refit pooled target models at each origin, using only earlier observations. Set `--target` on `features` when the source CSV contains multiple demand targets.

The Rust preparation command writes valid observations and reports invalid rows, duplicates, inconsistent series metadata, and missing or irregular intervals. It never infers zeros. This initial version materializes normalized rows in memory and is intended for bounded preparation runs. The Rust runtime consumes this Parquet and portable linear or numeric LightGBM artifacts to emit one-step forecasts; it rejects irregular input series.

## Run checks and open the viewer

```bash
make check
make dev
```

Open [http://localhost:8080/](http://localhost:8080/). The loopback-only Go API lists generated JSON artifacts from `data/results/`; you can also import artifacts through the browser.
