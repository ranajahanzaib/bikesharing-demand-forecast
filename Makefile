PYTHON ?= $(shell if [ -f .venv/bin/python ]; then echo .venv/bin/python; else echo python3; fi)
DEVELOPER_DIR ?= $(shell if [ -d /Library/Developer/CommandLineTools ]; then echo /Library/Developer/CommandLineTools; fi)
export DEVELOPER_DIR
GO_CACHE ?= /tmp/bikeshare-demand-forecast-go-cache
CARGO_CACHE ?= /tmp/bikeshare-cargo-home
PORT ?= 8080
BIXI_URL ?=
RAW_PATH ?= data/raw/bixi.zip
TRIPS ?=
DEMAND ?= data/processed/departures.csv
START_COLUMN ?=
ORIGIN_COLUMN ?=
TIMEZONE ?= America/Montreal
RESOLUTION ?= 1h
DATASET_ID ?= bixi-trip-history
SOURCE_LICENSE ?=
RUST_DEMAND ?= data/processed/departures.csv
RUST_PARQUET ?= data/normalized/demand.parquet
RUST_QUALITY ?= data/results/data-quality.json
RUST_MODEL ?= data/results/linear-model.json
RUST_FEATURES ?= configs/features/default.json
RUST_FORECAST ?= data/results/rust-forecast.json

.PHONY: help setup dev demo test lint check ingest inspect prepare prepare-rust validate features train-linear train-lightgbm train-xgboost train-catboost backtest backtest-linear backtest-lightgbm backtest-xgboost backtest-catboost forecast forecast-linear forecast-rust frontend-build web-dev clean

help:
	@printf '%s\n' 'Bikesharing Demand Forecast' '' '  make setup                         Install the local Python package' '  make dev                           Serve the local research viewer' '  make check                         Run Go, Python, JavaScript, and Rust checks' '  make ingest BIXI_URL=...           Download a raw source with the Go ingestion CLI' '  make prepare TRIPS=... START_COLUMN=... ORIGIN_COLUMN=...' '  make prepare-rust RUST_DEMAND=...  Validate demand CSV and write Parquet + quality report' '  make features DEMAND=...           Build origin-safe feature rows' '  make backtest DEMAND=... ARGS="--model seasonal_naive ..."' '  make backtest-linear DEMAND=...    Evaluate the linear model on rolling origins' '  make forecast DEMAND=... ARGS="--model seasonal_naive ..."' '  make forecast-rust                 Run one-step inference from Parquet' '' 'See docs/getting-started.md for the complete workflow.'
	@printf '%s\n' '  make train-lightgbm ARGS=...       Train a bounded LightGBM model' '  make train-xgboost ARGS=...        Train a bounded XGBoost model' '  make train-catboost ARGS=...       Train a bounded CPU CatBoost model' '  make backtest-lightgbm ARGS=...    Evaluate LightGBM on rolling origins' '  make backtest-xgboost ARGS=...     Evaluate XGBoost on rolling origins' '  make backtest-catboost ARGS=...    Evaluate CatBoost on rolling origins'

setup:
	$(PYTHON) -m pip install -e .

dev demo:
	GOCACHE="$(GO_CACHE)" go run ./services/api -addr 127.0.0.1:$(PORT)

test:
	$(PYTHON) -m unittest discover -s python/tests -v
	GOCACHE="$(GO_CACHE)" go test ./services/...
	RUSTUP_TOOLCHAIN=stable CARGO_HOME="$(CARGO_CACHE)" RUSTDOC="$$(rustup which --toolchain stable rustdoc)" cargo test --locked --workspace

lint:
	$(PYTHON) -m compileall -q python/bikeshare_forecast python/tests bikeshare_forecast.py
	node --check apps/web/app.js
	test -z "$(shell gofmt -l services)"
	GOCACHE="$(GO_CACHE)" go vet ./services/...
	cargo +stable fmt --all -- --check
	RUSTUP_TOOLCHAIN=stable CARGO_HOME="$(CARGO_CACHE)" RUSTDOC="$$(rustup which --toolchain stable rustdoc)" cargo clippy --locked --workspace --all-targets -- -D warnings

check: lint test

ingest:
	@test -n "$(BIXI_URL)" || (echo 'Set BIXI_URL to an official source download URL.' >&2; exit 2)
	go run ./services/ingestion download -url "$(BIXI_URL)" -output "$(RAW_PATH)" -dataset "$(DATASET_ID)" -license "$(SOURCE_LICENSE)"

inspect:
	$(PYTHON) -m bikeshare_forecast inspect "$(RAW_PATH)"

prepare:
	@test -n "$(TRIPS)" -a -n "$(START_COLUMN)" -a -n "$(ORIGIN_COLUMN)" || (echo 'Set TRIPS, START_COLUMN, and ORIGIN_COLUMN from the actual source schema.' >&2; exit 2)
	$(PYTHON) -m bikeshare_forecast aggregate "$(TRIPS)" "$(DEMAND)" --timestamp-column "$(START_COLUMN)" --location-column "$(ORIGIN_COLUMN)" --timezone "$(TIMEZONE)" --resolution "$(RESOLUTION)"

prepare-rust:
	RUSTUP_TOOLCHAIN=stable CARGO_HOME="$(CARGO_CACHE)" RUSTDOC="$$(rustup which --toolchain stable rustdoc)" cargo run --locked --package data-preparation -- prepare "$(RUST_DEMAND)" "$(RUST_PARQUET)" "$(RUST_QUALITY)" $(ARGS)

validate:
	$(PYTHON) -m bikeshare_forecast validate "$(DEMAND)"

features:
	$(PYTHON) -m bikeshare_forecast features "$(DEMAND)" data/results/features.json $(ARGS)

train-linear:
	$(PYTHON) -m bikeshare_forecast train-linear data/results/features.json data/results/linear-model.json $(ARGS)

train-lightgbm:
	$(PYTHON) -m bikeshare_forecast train-lightgbm data/results/features.json data/results/lightgbm-model.json $(ARGS)

train-xgboost:
	$(PYTHON) -m bikeshare_forecast train-xgboost data/results/features.json data/results/xgboost-model.json $(ARGS)

backtest-lightgbm:
	$(PYTHON) -m bikeshare_forecast backtest-lightgbm "$(DEMAND)" data/results/lightgbm-backtest.json $(ARGS)

backtest-xgboost:
	$(PYTHON) -m bikeshare_forecast backtest-xgboost "$(DEMAND)" data/results/xgboost-backtest.json $(ARGS)

train-catboost:
	$(PYTHON) -m bikeshare_forecast train-catboost data/results/features.json data/results/catboost-model.json $(ARGS)

backtest-catboost:
	$(PYTHON) -m bikeshare_forecast backtest-catboost "$(DEMAND)" data/results/catboost-backtest.json $(ARGS)

backtest:
	$(PYTHON) -m bikeshare_forecast backtest "$(DEMAND)" data/results/backtest.json $(ARGS)

backtest-linear:
	$(PYTHON) -m bikeshare_forecast backtest-linear "$(DEMAND)" data/results/linear-backtest.json $(ARGS)

forecast:
	$(PYTHON) -m bikeshare_forecast forecast "$(DEMAND)" data/results/forecast.json $(ARGS)

forecast-linear:
	$(PYTHON) -m bikeshare_forecast forecast-linear "$(DEMAND)" data/results/linear-model.json data/results/linear-forecast.json $(ARGS)

forecast-rust:
	RUSTUP_TOOLCHAIN=stable CARGO_HOME="$(CARGO_CACHE)" RUSTDOC="$$(rustup which --toolchain stable rustdoc)" cargo run --locked --package model-runtime -- forecast "$(RUST_PARQUET)" "$(RUST_MODEL)" "$(RUST_FEATURES)" "$(RUST_FORECAST)" $(ARGS)

frontend-build:
	pnpm --filter bikesharing-demand-forecast-web build

web-dev:
	pnpm --filter bikesharing-demand-forecast-web dev

clean:
	rm -rf build dist .pytest_cache .ruff_cache
