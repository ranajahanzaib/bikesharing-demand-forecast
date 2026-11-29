from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from .evaluation import make_forecast, metrics, rolling_origin
from .boosted import fit_lightgbm, predict_lightgbm
from .xgboost_model import fit_xgboost, predict_xgboost
from .catboost_model import fit_catboost, predict_catboost
from .features import FeatureRegistry, build_supervised_rows, compute_features
from .hierarchy import backtest_hierarchical, forecast_bottom_up, forecast_top_down, read_memberships
from .linear import fit_ridge, predict_ridge
from .models import LastValue, create_model
from .series import aggregate_trips, group_series, parse_timestamp, read_observations
from .weather import normalize_eccc_hourly


def _parse_order(value: str, size: int, label: str) -> tuple[int, ...]:
    try:
        parsed = tuple(int(part.strip()) for part in value.split(","))
    except ValueError as exc:
        raise ValueError(f"{label} must be comma-separated nonnegative integers") from exc
    if len(parsed) != size or any(part < 0 for part in parsed):
        raise ValueError(f"{label} must contain {size} comma-separated nonnegative integers")
    return parsed


def _sarima_configuration(args: argparse.Namespace) -> dict[str, object]:
    return {"order": list(_parse_order(args.sarima_order, 3, "--sarima-order")),
            "seasonal_order": list(_parse_order(args.sarima_seasonal_order, 4, "--sarima-seasonal-order")),
            "maxiter": args.sarima_maxiter}


def _make_model(args: argparse.Namespace):
    configuration = _sarima_configuration(args)
    return create_model(args.model, season_length=args.season_length, window=args.window,
                        alpha=args.alpha, beta=args.beta, gamma=args.gamma,
                        sarima_order=tuple(configuration["order"]),
                        sarima_seasonal_order=tuple(configuration["seasonal_order"]),
                        sarima_maxiter=args.sarima_maxiter)


def _add_sarima_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--sarima-order", default="1,0,0", metavar="P,D,Q")
    parser.add_argument("--sarima-seasonal-order", default="1,0,0,24", metavar="P,D,Q,S")
    parser.add_argument("--sarima-maxiter", type=int, default=100)


def _write_json(path: str, payload: dict[str, object], *, overwrite: bool = False) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and not overwrite:
        raise ValueError(f"refusing to overwrite existing result {output}; pass --overwrite to replace it")
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=output.parent,
                                         prefix=f".{output.name}.", suffix=".part", delete=False) as handle:
            temporary_path = Path(handle.name)
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        if overwrite:
            os.replace(temporary_path, output)
        else:
            os.link(temporary_path, output)
    except FileExistsError as exc:
        raise ValueError(f"refusing to overwrite existing result {output}; pass --overwrite to replace it") from exc
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _track_mlflow(args: argparse.Namespace) -> None:
    from .experiments import MLflowTracker
    tracker = MLflowTracker(tracking_uri=args.tracking_uri)
    run_id = tracker.log_evaluation_artifact(
        args.artifact,
        experiment_name=args.experiment,
        run_name=args.run_name,
    )
    print(f"Logged artifact {args.artifact} to MLflow experiment '{args.experiment}' with run ID: {run_id}")


def _query_parquet(args: argparse.Namespace) -> None:
    from .duckdb_engine import AnalyticalQueryEngine
    engine = AnalyticalQueryEngine(args.parquet)
    results = engine.execute_query(args.sql)
    if args.format == "json":
        print(json.dumps(results, indent=2))
    else:
        if not results:
            print("No rows returned.")
            return
        keys = list(results[0].keys())
        header = " | ".join(keys)
        sep = "-+-".join("-" * len(k) for k in keys)
        print(header)
        print(sep)
        for r in results:
            print(" | ".join(str(r.get(k, "")) for k in keys))


def _inspect(args: argparse.Namespace) -> None:
    path = Path(args.path)
    if path.is_dir():
        files = []
        for member in sorted(item for item in path.rglob("*") if item.is_file()):
            entry: dict[str, object] = {"path": str(member.relative_to(path)), "size_bytes": member.stat().st_size}
            if member.suffix.lower() == ".csv":
                with member.open(newline="", encoding="utf-8-sig") as handle:
                    entry["columns"] = next(csv.reader(handle), [])
            files.append(entry)
        if not files:
            raise ValueError("directory contains no files")
        print(json.dumps({"directory": str(path), "files": files}, indent=2))
        return
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            names = [item.filename for item in archive.infolist() if not item.is_dir()]
            if not names:
                raise ValueError("ZIP archive contains no files")
            print(json.dumps({"archive": str(path), "members": names}, indent=2))
        return
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
    if not header:
        raise ValueError("CSV has no header")
    print(json.dumps({"file": str(path), "columns": header}, indent=2))


def _normalize_weather(args: argparse.Namespace) -> None:
    report = normalize_eccc_hourly(args.source, args.output, args.report, args.station_id, args.utc_offset, args.overwrite)
    print(json.dumps(report, indent=2))


def _forecast_hierarchy(args: argparse.Namespace) -> None:
    observations = read_observations(args.input)
    memberships = read_memberships(args.memberships)
    model = _make_model(args)
    if args.method == "bottom_up":
        forecasts = forecast_bottom_up(observations, memberships, model, args.horizon)
    else:
        forecasts = forecast_top_down(observations, memberships, model, args.horizon, args.allocation_window)
    _write_json(args.output, {"schema_version": "1.0.0", "artifact_type": "hierarchical_forecast",
                              "model": args.model, "input": args.input, "input_sha256": _sha256(args.input),
                              "membership_input": args.memberships, "membership_sha256": _sha256(args.memberships),
                              "hierarchy_method": args.method,
                              "configuration": {"horizon": args.horizon, "season_length": args.season_length,
                                                "window": args.window, "alpha": args.alpha,
                                                "beta": args.beta, "gamma": args.gamma, **_sarima_configuration(args), "method": args.method,
                                                "allocation_window": args.allocation_window if args.method == "top_down" else None},
                              "created_at": datetime.now(timezone.utc).isoformat(), "forecasts": forecasts},
                overwrite=args.overwrite)
    print(f"Wrote {len(forecasts)} station, district, and city bottom-up forecast points to {args.output}")


def _backtest_hierarchy(args: argparse.Namespace) -> None:
    observations = read_observations(args.input)
    memberships = read_memberships(args.memberships)
    model = _make_model(args)
    evaluations = backtest_hierarchical(observations, memberships, model, horizon=args.horizon,
                                        folds=args.folds, min_train_size=args.min_train_size,
                                        method=args.method, allocation_window=args.allocation_window)
    _write_json(args.output, {"schema_version": "1.0.0", "artifact_type": "hierarchical_evaluation",
                              "model": args.model, "input": args.input, "input_sha256": _sha256(args.input),
                              "membership_input": args.memberships, "membership_sha256": _sha256(args.memberships),
                              "hierarchy_method": args.method,
                              "configuration": {"horizon": args.horizon, "folds": args.folds,
                                                "min_train_size": args.min_train_size,
                                                "season_length": args.season_length, "window": args.window,
                                                "alpha": args.alpha, "beta": args.beta, "gamma": args.gamma,
                                                **_sarima_configuration(args),
                                                "method": args.method,
                                                "allocation_window": args.allocation_window if args.method == "top_down" else None},
                              "created_at": datetime.now(timezone.utc).isoformat(), "evaluations": evaluations},
                overwrite=args.overwrite)
    print(f"Wrote {len(evaluations)} station, district, and city {args.method} evaluations to {args.output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bikeshare-forecast", description="Bike-share data preparation and reproducible baseline forecasting")
    sub = parser.add_subparsers(dest="command", required=True)
    track_parser = sub.add_parser("track-mlflow", help="log evaluation artifact to MLflow experiment tracking")
    track_parser.add_argument("--artifact", required=True, help="path to evaluation JSON artifact")
    track_parser.add_argument("--experiment", default="bikeshare-demand-experiments", help="MLflow experiment name")
    track_parser.add_argument("--run-name", help="custom run name")
    track_parser.add_argument("--tracking-uri", help="custom MLflow tracking URI")
    track_parser.set_defaults(func=_track_mlflow)
    query_parser = sub.add_parser("query-parquet", help="run analytical DuckDB SQL query against Parquet dataset")
    query_parser.add_argument("--parquet", required=True, help="path to parquet file")
    query_parser.add_argument("--sql", required=True, help="SQL query to execute (view name: 'departures')")
    query_parser.add_argument("--format", choices=["table", "json"], default="table", help="output format")
    query_parser.set_defaults(func=_query_parquet)
    inspect = sub.add_parser("inspect", help="inspect a CSV header or ZIP member list")
    inspect.add_argument("path")
    inspect.set_defaults(func=_inspect)
    weather = sub.add_parser("normalize-weather", help="normalize an ECCC hourly CSV with an explicit fixed LST offset")
    weather.add_argument("source", help="raw ECCC hourly CSV")
    weather.add_argument("output", help="canonical weather-observation CSV")
    weather.add_argument("report", help="quality and provenance JSON report")
    weather.add_argument("--station-id", required=True, help="ECCC historical-download station number")
    weather.add_argument("--utc-offset", required=True, help="fixed local-standard-time offset, such as -05:00")
    weather.add_argument("--overwrite", action="store_true")
    weather.set_defaults(func=_normalize_weather)
    hierarchy = sub.add_parser("forecast-hierarchy", help="forecast station series and sum coherent district and city points")
    hierarchy.add_argument("input", help="canonical station-level demand CSV")
    hierarchy.add_argument("memberships", help="effective-dated station_id,district_id,valid_from,valid_to CSV")
    hierarchy.add_argument("output", help="viewer-compatible hierarchical forecast JSON")
    hierarchy.add_argument("--method", choices=["bottom_up", "top_down"], default="bottom_up")
    hierarchy.add_argument("--model", choices=["last_value", "historical_mean", "historical_seasonal_mean", "seasonal_naive", "moving_average",
                                                  "exponential_smoothing", "holt_linear", "holt_winters_additive", "sarima"], default="seasonal_naive")
    hierarchy.add_argument("--horizon", type=int, default=24)
    hierarchy.add_argument("--allocation-window", type=int, default=168,
                           help="trailing training observations used for top-down station shares")
    hierarchy.add_argument("--season-length", type=int, default=24)
    hierarchy.add_argument("--window", type=int, default=24)
    hierarchy.add_argument("--alpha", type=float, default=0.3)
    hierarchy.add_argument("--beta", type=float, default=0.1)
    hierarchy.add_argument("--gamma", type=float, default=0.1)
    _add_sarima_arguments(hierarchy)
    hierarchy.add_argument("--overwrite", action="store_true")
    hierarchy.set_defaults(func=_forecast_hierarchy)
    hierarchy_backtest = sub.add_parser("backtest-hierarchy", help="evaluate coherent station, district, and city forecasts at shared rolling origins")
    hierarchy_backtest.add_argument("input", help="canonical station-level demand CSV")
    hierarchy_backtest.add_argument("memberships", help="effective-dated station_id,district_id,valid_from,valid_to CSV")
    hierarchy_backtest.add_argument("output", help="viewer-compatible hierarchical evaluation JSON")
    hierarchy_backtest.add_argument("--method", choices=["bottom_up", "top_down"], default="bottom_up")
    hierarchy_backtest.add_argument("--model", choices=["last_value", "historical_mean", "historical_seasonal_mean", "seasonal_naive", "moving_average",
                                                          "exponential_smoothing", "holt_linear", "holt_winters_additive", "sarima"], default="seasonal_naive")
    hierarchy_backtest.add_argument("--horizon", type=int, default=24)
    hierarchy_backtest.add_argument("--folds", type=int, default=5)
    hierarchy_backtest.add_argument("--min-train-size", type=int, default=168)
    hierarchy_backtest.add_argument("--allocation-window", type=int, default=168,
                                    help="trailing training observations used for top-down station shares")
    hierarchy_backtest.add_argument("--season-length", type=int, default=24)
    hierarchy_backtest.add_argument("--window", type=int, default=24)
    hierarchy_backtest.add_argument("--alpha", type=float, default=0.3)
    hierarchy_backtest.add_argument("--beta", type=float, default=0.1)
    hierarchy_backtest.add_argument("--gamma", type=float, default=0.1)
    _add_sarima_arguments(hierarchy_backtest)
    hierarchy_backtest.add_argument("--overwrite", action="store_true")
    hierarchy_backtest.set_defaults(func=_backtest_hierarchy)
    aggregate = sub.add_parser("aggregate", help="aggregate recorded trip departures by interval and origin")
    aggregate.add_argument("source")
    aggregate.add_argument("output")
    aggregate.add_argument("--timestamp-column", help="observed departure timestamp field")
    aggregate.add_argument("--location-column", help="origin station or zone field")
    aggregate.add_argument("--end-timestamp-column", help="observed arrival timestamp field")
    aggregate.add_argument("--destination-column", help="destination station or zone field")
    aggregate.add_argument("--location-id", help="override location to aggregate all trips, e.g. city")
    aggregate.add_argument("--target", choices=["departures", "arrivals", "total_activity", "net_flow"], default="departures")
    aggregate.add_argument("--resolution", choices=["15m", "30m", "1h", "1d", "1w"], default="1h")
    aggregate.add_argument("--timezone", default="UTC", help="IANA time zone for local calendar bucket boundaries")
    aggregate.add_argument("--fill-missing-intervals", choices=["zero"], help="explicitly treat absent intervals as zero observed departures")
    aggregate.add_argument("--overwrite", action="store_true", help="replace an existing demand output")
    aggregate.set_defaults(func=_aggregate)
    validate = sub.add_parser("validate", help="validate canonical demand observations")
    validate.add_argument("input")
    validate.set_defaults(func=lambda a: print(json.dumps({"observations": len(read_observations(a.input)), "status": "valid"}, indent=2)))
    features = sub.add_parser("features", help="build an origin-safe supervised feature artifact")
    features.add_argument("input")
    features.add_argument("output")
    features.add_argument("--config", default="configs/features/default.json")
    features.add_argument("--target", choices=["departures", "arrivals", "total_activity", "net_flow"],
                          help="include only one target when the demand file contains several")
    features.add_argument("--overwrite", action="store_true")
    features.set_defaults(func=_features)
    train = sub.add_parser("train-linear", help="fit an interpretable regularized linear model from a feature artifact")
    train.add_argument("input", help="feature_frame JSON produced by the features command")
    train.add_argument("output", help="portable JSON model artifact")
    train.add_argument("--alpha", type=float, default=1.0, help="positive Ridge regularization strength")
    train.add_argument("--holdout-size", type=int, default=0,
                       help="number of latest distinct timestamps reserved for chronological evaluation")
    train.add_argument("--overwrite", action="store_true")
    train.set_defaults(func=_train_linear)
    train_boosted = sub.add_parser("train-lightgbm", help="fit bounded LightGBM regression from a feature artifact")
    train_boosted.add_argument("input", help="feature_frame JSON produced by the features command")
    train_boosted.add_argument("output", help="versioned LightGBM model JSON")
    train_boosted.add_argument("--holdout-size", type=int, default=0,
                                help="latest distinct timestamps reserved for chronological evaluation")
    train_boosted.add_argument("--n-estimators", type=int, default=200, help="boosting iterations, bounded to 1..500")
    train_boosted.add_argument("--learning-rate", type=float, default=0.05, help="bounded to 0.005..0.3")
    train_boosted.add_argument("--num-leaves", type=int, default=31, help="bounded to 2..128")
    train_boosted.add_argument("--max-depth", type=int, default=8, help="bounded to 1..12")
    train_boosted.add_argument("--overwrite", action="store_true")
    train_boosted.set_defaults(func=_train_lightgbm)
    train_xgboost = sub.add_parser("train-xgboost", help="fit bounded XGBoost regression from a feature artifact")
    train_xgboost.add_argument("input", help="feature_frame JSON produced by the features command")
    train_xgboost.add_argument("output", help="versioned XGBoost model JSON")
    train_xgboost.add_argument("--holdout-size", type=int, default=0)
    train_xgboost.add_argument("--n-estimators", type=int, default=200)
    train_xgboost.add_argument("--learning-rate", type=float, default=0.05)
    train_xgboost.add_argument("--num-leaves", type=int, default=31)
    train_xgboost.add_argument("--max-depth", type=int, default=8)
    train_xgboost.add_argument("--overwrite", action="store_true")
    train_xgboost.set_defaults(func=_train_xgboost)
    train_catboost = sub.add_parser("train-catboost", help="fit bounded CPU CatBoost regression from a feature artifact")
    train_catboost.add_argument("input")
    train_catboost.add_argument("output")
    train_catboost.add_argument("--holdout-size", type=int, default=0)
    train_catboost.add_argument("--n-estimators", type=int, default=200)
    train_catboost.add_argument("--learning-rate", type=float, default=0.05)
    train_catboost.add_argument("--max-depth", type=int, default=6)
    train_catboost.add_argument("--overwrite", action="store_true")
    train_catboost.set_defaults(func=_train_catboost)
    lightgbm_backtest = sub.add_parser("backtest-lightgbm", help="evaluate LightGBM with pooled expanding one-step origins")
    lightgbm_backtest.add_argument("input", help="canonical demand CSV")
    lightgbm_backtest.add_argument("output", help="evaluation JSON output")
    lightgbm_backtest.add_argument("--config", default="configs/features/default.json")
    lightgbm_backtest.add_argument("--folds", type=int, default=5, help="bounded to 1..20")
    lightgbm_backtest.add_argument("--min-train-size", type=int, default=200)
    lightgbm_backtest.add_argument("--n-estimators", type=int, default=200)
    lightgbm_backtest.add_argument("--learning-rate", type=float, default=0.05)
    lightgbm_backtest.add_argument("--num-leaves", type=int, default=31)
    lightgbm_backtest.add_argument("--max-depth", type=int, default=8)
    lightgbm_backtest.add_argument("--overwrite", action="store_true")
    lightgbm_backtest.set_defaults(func=_backtest_lightgbm)
    xgboost_backtest = sub.add_parser("backtest-xgboost", help="evaluate XGBoost with pooled expanding one-step origins")
    xgboost_backtest.add_argument("input", help="canonical demand CSV")
    xgboost_backtest.add_argument("output", help="evaluation JSON output")
    xgboost_backtest.add_argument("--config", default="configs/features/default.json")
    xgboost_backtest.add_argument("--folds", type=int, default=5)
    xgboost_backtest.add_argument("--min-train-size", type=int, default=200)
    xgboost_backtest.add_argument("--n-estimators", type=int, default=200)
    xgboost_backtest.add_argument("--learning-rate", type=float, default=0.05)
    xgboost_backtest.add_argument("--num-leaves", type=int, default=31)
    xgboost_backtest.add_argument("--max-depth", type=int, default=8)
    xgboost_backtest.add_argument("--overwrite", action="store_true")
    xgboost_backtest.set_defaults(func=_backtest_xgboost)
    catboost_backtest = sub.add_parser("backtest-catboost", help="evaluate CatBoost with pooled expanding one-step origins")
    catboost_backtest.add_argument("input"); catboost_backtest.add_argument("output")
    catboost_backtest.add_argument("--config", default="configs/features/default.json")
    catboost_backtest.add_argument("--folds", type=int, default=5)
    catboost_backtest.add_argument("--min-train-size", type=int, default=200)
    catboost_backtest.add_argument("--n-estimators", type=int, default=200)
    catboost_backtest.add_argument("--learning-rate", type=float, default=0.05)
    catboost_backtest.add_argument("--max-depth", type=int, default=6)
    catboost_backtest.add_argument("--overwrite", action="store_true")
    catboost_backtest.set_defaults(func=_backtest_catboost)
    predict = sub.add_parser("forecast-linear", help="forecast one interval ahead with a portable linear model artifact")
    predict.add_argument("input", help="canonical demand CSV")
    predict.add_argument("model", help="regularized linear model JSON")
    predict.add_argument("output", help="forecast JSON output")
    predict.add_argument("--config", default="configs/features/default.json")
    predict.add_argument("--overwrite", action="store_true")
    predict.set_defaults(func=_forecast_linear)
    linear_backtest = sub.add_parser("backtest-linear", help="evaluate the linear model with one-step expanding rolling origins")
    linear_backtest.add_argument("input", help="canonical demand CSV")
    linear_backtest.add_argument("output", help="evaluation JSON output")
    linear_backtest.add_argument("--config", default="configs/features/default.json")
    linear_backtest.add_argument("--alpha", type=float, default=1.0)
    linear_backtest.add_argument("--folds", type=int, default=5)
    linear_backtest.add_argument("--min-train-size", type=int, default=200,
                                 help="minimum observations before each one-step forecast")
    linear_backtest.add_argument("--overwrite", action="store_true")
    linear_backtest.set_defaults(func=_backtest_linear)
    for command in ("forecast", "backtest"):
        run = sub.add_parser(command, help=f"compute {command} results from observed demand")
        run.add_argument("input")
        run.add_argument("output")
        run.add_argument("--model", choices=["last_value", "historical_mean", "historical_seasonal_mean", "seasonal_naive", "moving_average",
                                             "exponential_smoothing", "holt_linear", "holt_winters_additive", "sarima"], default="seasonal_naive")
        run.add_argument("--horizon", type=int, default=24)
        run.add_argument("--season-length", type=int, default=24)
        run.add_argument("--window", type=int, default=24)
        run.add_argument("--alpha", type=float, default=0.3, help="level smoothing parameter for exponential smoothing")
        run.add_argument("--beta", type=float, default=0.1, help="trend smoothing parameter for Holt models")
        run.add_argument("--gamma", type=float, default=0.1, help="seasonal smoothing parameter for Holt-Winters")
        _add_sarima_arguments(run)
        if command == "backtest":
            run.add_argument("--folds", type=int, default=5)
            run.add_argument("--min-train-size", type=int, default=168)
        run.add_argument("--overwrite", action="store_true", help="replace an existing result artifact")
        run.set_defaults(func=_forecast if command == "forecast" else _backtest)
    return parser


def _forecast(args: argparse.Namespace) -> None:
    model = _make_model(args)
    results = []
    for (location, target), rows in group_series(read_observations(args.input)).items():
        results.extend({"location_id": location, "target": target, **point} for point in make_forecast(rows, model, args.horizon))
    _write_json(args.output, {"schema_version": "1.0.0", "model": args.model, "input": args.input,
                              "input_sha256": _sha256(args.input),
                              "configuration": {"horizon": args.horizon, "season_length": args.season_length, "window": args.window,
                                                "alpha": args.alpha, "beta": args.beta, "gamma": args.gamma,
                                                **_sarima_configuration(args)},
                              "created_at": datetime.now(timezone.utc).isoformat(), "forecasts": results}, overwrite=args.overwrite)
    print(f"Wrote {len(results)} data-derived forecast points to {args.output}")


def _aggregate(args: argparse.Namespace) -> None:
    summary = aggregate_trips(
        args.source, args.output, args.timestamp_column, args.location_column,
        args.resolution, args.timezone, args.fill_missing_intervals == "zero", args.overwrite,
        target=args.target, end_timestamp_column=args.end_timestamp_column,
        destination_column=args.destination_column, location_id=args.location_id,
    )
    print(json.dumps(summary, indent=2))


def _features(args: argparse.Namespace) -> None:
    registry = FeatureRegistry.from_path(args.config)
    frames = []
    for (location, target), rows in group_series(read_observations(args.input)).items():
        if args.target and target != args.target:
            continue
        feature_rows = build_supervised_rows(rows, registry)
        frames.extend({"location_id": location, "target": target, "timestamp": row.timestamp.isoformat(),
                       "observed_value": row.observed_value, "features": row.features} for row in feature_rows)
    if not frames:
        raise ValueError("input contains no series for the requested feature target")
    _write_json(args.output, {
        "schema_version": "1.0.0", "artifact_type": "feature_frame", "input": args.input,
        "input_sha256": _sha256(args.input), "feature_set_id": registry.feature_set_id,
        "feature_schema_hash": registry.schema_hash, "features": registry.describe(), "rows": frames,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }, overwrite=args.overwrite)
    print(f"Wrote {len(frames)} origin-safe feature rows to {args.output}")


def _train_linear(args: argparse.Namespace) -> None:
    try:
        payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not read feature artifact {args.input}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("feature artifact must be a JSON object")
    model = fit_ridge(payload, alpha=args.alpha, holdout_size=args.holdout_size)
    model["input"] = args.input
    _write_json(args.output, model, overwrite=args.overwrite)
    print(f"Wrote regularized linear model artifact to {args.output}")


def _train_lightgbm(args: argparse.Namespace) -> None:
    if Path(args.input).stat().st_size > 256 * 1024 * 1024:
        raise ValueError("feature artifact exceeds the 256 MiB local training input limit")
    try:
        payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not read feature artifact {args.input}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("feature artifact must be a JSON object")
    model = fit_lightgbm(payload, holdout_size=args.holdout_size, n_estimators=args.n_estimators,
                         learning_rate=args.learning_rate, num_leaves=args.num_leaves, max_depth=args.max_depth)
    model["input"] = args.input
    _write_json(args.output, model, overwrite=args.overwrite)
    print(f"Wrote LightGBM model artifact to {args.output}")


def _train_xgboost(args: argparse.Namespace) -> None:
    if Path(args.input).stat().st_size > 256 * 1024 * 1024:
        raise ValueError("feature artifact exceeds the 256 MiB local training input limit")
    try:
        payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not read feature artifact {args.input}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("feature artifact must be a JSON object")
    model = fit_xgboost(payload, holdout_size=args.holdout_size, n_estimators=args.n_estimators,
                        learning_rate=args.learning_rate, num_leaves=args.num_leaves, max_depth=args.max_depth)
    model["input"] = args.input
    _write_json(args.output, model, overwrite=args.overwrite)
    print(f"Wrote XGBoost model artifact to {args.output}")


def _train_catboost(args: argparse.Namespace) -> None:
    if Path(args.input).stat().st_size > 256 * 1024 * 1024:
        raise ValueError("feature artifact exceeds the 256 MiB local training input limit")
    try: payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc: raise ValueError(f"could not read feature artifact {args.input}: {exc}") from exc
    if not isinstance(payload, dict): raise ValueError("feature artifact must be a JSON object")
    model = fit_catboost(payload, holdout_size=args.holdout_size, n_estimators=args.n_estimators,
                         learning_rate=args.learning_rate, max_depth=args.max_depth)
    model["input"] = args.input
    _write_json(args.output, model, overwrite=args.overwrite)
    print(f"Wrote CatBoost model artifact to {args.output}")


def _backtest_lightgbm(args: argparse.Namespace) -> None:
    _backtest_boosted(args, "lightgbm")


def _backtest_xgboost(args: argparse.Namespace) -> None:
    _backtest_boosted(args, "xgboost")


def _backtest_catboost(args: argparse.Namespace) -> None:
    _backtest_boosted(args, "catboost")


def _backtest_boosted(args: argparse.Namespace, backend: str) -> None:
    if not 1 <= args.folds <= 20 or args.min_train_size < 3:
        raise ValueError("folds must be 1..20 and min-train-size must be at least 3")
    trainer, predictor = {"lightgbm": (fit_lightgbm, predict_lightgbm),
                          "xgboost": (fit_xgboost, predict_xgboost),
                          "catboost": (fit_catboost, predict_catboost)}[backend]
    registry = FeatureRegistry.from_path(args.config)
    series = group_series(read_observations(args.input))
    records_by_key = {}
    pooled_by_target: dict[str, list[dict[str, object]]] = {}
    origins_by_key: dict[tuple[str, str], dict[datetime, int]] = {}
    for key, rows in series.items():
        feature_rows = build_supervised_rows(rows, registry)
        records = [{"location_id": key[0], "target": key[1], "timestamp": row.timestamp.isoformat(),
                    "observed_value": row.observed_value, "features": dict(row.features)}
                   for row in feature_rows]
        records_by_key[key] = records
        pooled_by_target.setdefault(key[1], []).extend(records)
        first_origin = max(args.min_train_size, len(rows) - args.folds)
        origins = list(range(first_origin, len(rows)))[:args.folds]
        if not origins:
            raise ValueError(f"{key[0]}/{key[1]} needs at least {args.min_train_size + 1} observations")
        origins_by_key[key] = {rows[index].timestamp: index for index in origins}
    for target_records in pooled_by_target.values():
        target_records.sort(key=lambda row: (parse_timestamp(str(row["timestamp"])), str(row["location_id"])))

    evaluations_by_key: dict[tuple[str, str], dict[str, object]] = {}
    feature_ids_by_target: dict[str, list[str]] = {}
    for target, pooled_records in pooled_by_target.items():
        origin_times = sorted({timestamp for key, origins in origins_by_key.items()
                               if key[1] == target for timestamp in origins})
        for origin_time in origin_times:
            train_records = [record for record in pooled_records
                             if parse_timestamp(str(record["timestamp"])) < origin_time]
            train_payload = {"artifact_type": "feature_frame", "features": registry.describe(),
                             "feature_set_id": registry.feature_set_id, "feature_schema_hash": registry.schema_hash,
                             "rows": train_records}
            settings = {"n_estimators": args.n_estimators, "learning_rate": args.learning_rate,
                        "max_depth": args.max_depth, "feature_ids": feature_ids_by_target.get(target)}
            if backend != "catboost": settings["num_leaves"] = args.num_leaves
            model = trainer(train_payload, **settings)
            feature_ids_by_target.setdefault(target, model["feature_ids"])
            for key, indices in origins_by_key.items():
                if key[1] != target or origin_time not in indices:
                    continue
                index = indices[origin_time]
                rows = series[key]
                record = records_by_key[key][index]
                prediction = predictor(model, record["features"])
                evaluation = evaluations_by_key.setdefault(key, {"actuals": [], "predictions": [], "folds": [], "scales": []})
                evaluation["actuals"].append(rows[index].value)
                evaluation["predictions"].append(prediction)
                differences = [rows[pos].value - rows[pos - 1].value for pos in range(1, index)]
                evaluation["scales"].append((sum(abs(value) for value in differences) / len(differences),
                                             sum(value * value for value in differences) / len(differences)))
                evaluation["folds"].append({"origin_index": index, "train_start": rows[0].timestamp.isoformat(),
                                            "train_end": rows[index - 1].timestamp.isoformat(),
                                            "validation_start": rows[index].timestamp.isoformat(),
                                            "validation_end": rows[index].timestamp.isoformat(),
                                            "actuals": [rows[index].value], "predictions": [prediction]})

    evaluations = []
    for key, result in evaluations_by_key.items():
        scales = result["scales"]
        mean_abs_scale = sum(item[0] for item in scales) / len(scales)
        mean_squared_scale = sum(item[1] for item in scales) / len(scales)
        evaluations.append({"location_id": key[0], "target": key[1],
                            "metrics": metrics(result["actuals"], result["predictions"], (),
                                               mase_scale_override=mean_abs_scale,
                                               rmsse_scale_override=mean_squared_scale),
                            "folds": result["folds"]})
    if not evaluations:
        raise ValueError("no LightGBM rolling-origin evaluations were produced")
    configuration = {"horizon": 1, "folds": args.folds, "min_train_size": args.min_train_size,
                     "n_estimators": args.n_estimators, "learning_rate": args.learning_rate,
                     "max_depth": args.max_depth, "num_threads": 1, "seed": 0,
                     "feature_set_id": registry.feature_set_id, "feature_schema_hash": registry.schema_hash,
                     "feature_ids_by_target": feature_ids_by_target}
    if backend != "catboost": configuration["num_leaves"] = args.num_leaves
    _write_json(args.output, {"schema_version": "1.0.0", "model": backend, "input": args.input,
                              "input_sha256": _sha256(args.input),
                              "configuration": configuration,
                              "created_at": datetime.now(timezone.utc).isoformat(), "evaluations": evaluations},
                overwrite=args.overwrite)
    print(f"Wrote {len(evaluations)} one-step {backend} rolling-origin evaluations to {args.output}")


def _forecast_linear(args: argparse.Namespace) -> None:
    try:
        model = json.loads(Path(args.model).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not read model artifact {args.model}: {exc}") from exc
    if not isinstance(model, dict) or model.get("artifact_type") != "linear_model":
        raise ValueError("model input must be a regularized linear model artifact")
    registry = FeatureRegistry.from_path(args.config)
    if model.get("feature_schema_hash") != registry.schema_hash:
        raise ValueError("model feature schema hash does not match the supplied feature configuration")
    if model.get("feature_set_id") != registry.feature_set_id:
        raise ValueError("model feature set does not match the supplied feature configuration")
    forecasts = []
    for (location, target), rows in group_series(read_observations(args.input)).items():
        if target != model.get("target"):
            continue
        point = make_forecast(rows, LastValue(), 1)[0]
        target_time = parse_timestamp(point["target_timestamp"])
        features = compute_features(registry, target_timestamp=target_time, timezone_name=rows[-1].timezone_name,
                                    history=[row.value for row in rows], temporal_resolution=rows[-1].temporal_resolution)
        prediction = predict_ridge(model, features)
        forecasts.append({"location_id": location, "target": target, "forecast_origin": rows[-1].timestamp.isoformat(),
                          "target_timestamp": point["target_timestamp"], "horizon": 1, "point_prediction": prediction})
    if not forecasts:
        raise ValueError(f"input contains no series for model target {model.get('target')!r}")
    _write_json(args.output, {"schema_version": "1.0.0", "model": "regularized_linear", "input": args.input,
                              "input_sha256": _sha256(args.input), "model_artifact": args.model,
                              "configuration": {"feature_set_id": registry.feature_set_id,
                                                "feature_schema_hash": registry.schema_hash, "horizon": 1},
                              "created_at": datetime.now(timezone.utc).isoformat(), "forecasts": forecasts},
                overwrite=args.overwrite)
    print(f"Wrote {len(forecasts)} one-step linear forecasts to {args.output}")


def _backtest_linear(args: argparse.Namespace) -> None:
    if args.folds < 1 or args.min_train_size < 2:
        raise ValueError("folds must be positive and min-train-size must be at least 2")
    registry = FeatureRegistry.from_path(args.config)
    observations = read_observations(args.input)
    series = group_series(observations)
    feature_records_by_key = {}
    for key, rows in series.items():
        feature_rows = build_supervised_rows(rows, registry)
        feature_records_by_key[key] = [{"location_id": key[0], "target": key[1], "timestamp": row.timestamp.isoformat(),
                                        "observed_value": row.observed_value, "features": dict(row.features)}
                                       for row in feature_rows]
    pooled_records_by_target = {}
    for (_, target), records in feature_records_by_key.items():
        pooled_records_by_target.setdefault(target, []).extend(records)
    for target_records in pooled_records_by_target.values():
        target_records.sort(key=lambda row: (parse_timestamp(row["timestamp"]), row["location_id"]))
    evaluations = []
    for (location, target), rows in series.items():
        feature_records = feature_records_by_key[location, target]
        first_origin = max(args.min_train_size, len(rows) - args.folds)
        origins = list(range(first_origin, len(rows)))[:args.folds]
        if not origins:
            raise ValueError(f"{location}/{target} needs at least {args.min_train_size + 1} observations")
        folds_out = []
        actuals = []
        predictions = []
        fold_scales = []
        model_cache = {}
        for origin in origins:
            actual_row = rows[origin]
            if actual_row.timestamp not in model_cache:
                train_records = [record for record in pooled_records_by_target[target]
                                 if parse_timestamp(record["timestamp"]) < actual_row.timestamp]
                train_payload = {"artifact_type": "feature_frame", "features": registry.describe(),
                                 "feature_set_id": registry.feature_set_id, "feature_schema_hash": registry.schema_hash,
                                 "rows": train_records}
                model_cache[actual_row.timestamp] = fit_ridge(train_payload, alpha=args.alpha)
            model = model_cache[actual_row.timestamp]
            prediction = predict_ridge(model, feature_records[origin]["features"])
            actuals.append(actual_row.value)
            predictions.append(prediction)
            training_values = [row.value for row in rows[:origin]]
            differences = [training_values[index] - training_values[index - 1]
                           for index in range(1, len(training_values))]
            fold_scales.append((sum(abs(value) for value in differences) / len(differences),
                               sum(value * value for value in differences) / len(differences)))
            folds_out.append({"origin_index": origin, "train_start": rows[0].timestamp.isoformat(),
                              "train_end": rows[origin - 1].timestamp.isoformat(),
                              "validation_start": actual_row.timestamp.isoformat(),
                              "validation_end": actual_row.timestamp.isoformat(),
                              "actuals": [actual_row.value], "predictions": [prediction]})
        mean_abs_scale = sum(item[0] for item in fold_scales) / len(fold_scales)
        mean_squared_scale = sum(item[1] for item in fold_scales) / len(fold_scales)
        evaluations.append({"location_id": location, "target": target,
                            "metrics": metrics(actuals, predictions, (), mase_scale_override=mean_abs_scale,
                                               rmsse_scale_override=mean_squared_scale),
                            "folds": folds_out})
    _write_json(args.output, {"schema_version": "1.0.0", "model": "regularized_linear", "input": args.input,
                              "input_sha256": _sha256(args.input),
                              "configuration": {"horizon": 1, "folds": args.folds,
                                                "min_train_size": args.min_train_size, "alpha": args.alpha,
                                                "feature_set_id": registry.feature_set_id,
                                                "feature_schema_hash": registry.schema_hash},
                              "created_at": datetime.now(timezone.utc).isoformat(), "evaluations": evaluations},
                overwrite=args.overwrite)
    print(f"Wrote {len(evaluations)} one-step rolling-origin linear evaluations to {args.output}")


def _backtest(args: argparse.Namespace) -> None:
    model = _make_model(args)
    evaluations = []
    for (location, target), rows in group_series(read_observations(args.input)).items():
        folds, scores = rolling_origin(rows, model, horizon=args.horizon, folds=args.folds, min_train_size=args.min_train_size)
        evaluations.append({"location_id": location, "target": target, "metrics": scores,
                            "folds": [{"origin_index": f.origin_index, "train_start": f.train_start.isoformat(),
                                       "train_end": f.train_end.isoformat(), "validation_start": f.validation_start.isoformat(),
                                       "validation_end": f.validation_end.isoformat(), "actuals": f.actuals,
                                       "predictions": f.predictions} for f in folds]})
    _write_json(args.output, {"schema_version": "1.0.0", "model": args.model, "input": args.input,
                              "input_sha256": _sha256(args.input),
                              "configuration": {"horizon": args.horizon, "folds": args.folds,
                                                "min_train_size": args.min_train_size,
                                                "season_length": args.season_length, "window": args.window,
                                                "alpha": args.alpha, "beta": args.beta, "gamma": args.gamma,
                                                **_sarima_configuration(args)},
                              "created_at": datetime.now(timezone.utc).isoformat(), "evaluations": evaluations}, overwrite=args.overwrite)
    print(f"Wrote {len(evaluations)} rolling-origin evaluations to {args.output}")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        args.func(args)
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
