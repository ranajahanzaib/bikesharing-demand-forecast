from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bikeshare_forecast.evaluation import make_forecast, metrics, rolling_origin
from bikeshare_forecast.features import FeatureRegistry, build_supervised_rows, compute_features
from bikeshare_forecast.models import HistoricalMean, HistoricalSeasonalMean, HoltLinear, HoltWintersAdditive, LastValue, MovingAverage, SeasonalNaive, ExponentialSmoothing
from bikeshare_forecast.boosted import fit_lightgbm
from bikeshare_forecast.xgboost_model import fit_xgboost
from bikeshare_forecast.catboost_model import fit_catboost
from bikeshare_forecast.series import Observation, aggregate_trips, group_series, read_observations, validate_regular


class BaselineTests(unittest.TestCase):
    def test_baselines(self) -> None:
        self.assertEqual(LastValue().predict([1, 2, 3], 3), [3, 3, 3])
        self.assertEqual(HistoricalMean().predict([1, 2, 3], 2), [2, 2])
        self.assertEqual(HistoricalSeasonalMean(4).predict([1, 2, 3, 4, 5, 6, 7, 8], 6), [3, 4, 5, 6, 3, 4])
        self.assertEqual(SeasonalNaive(3).predict([1, 2, 3, 4, 5, 6], 5), [4, 5, 6, 4, 5])
        self.assertEqual(MovingAverage(2).predict([1, 2, 5], 2), [3.5, 3.5])

    def test_rejects_short_history_and_invalid_horizon(self) -> None:
        with self.assertRaises(ValueError):
            SeasonalNaive(4).predict([1, 2, 3], 1)
        with self.assertRaises(ValueError):
            HistoricalSeasonalMean(4).predict([1, 2, 3], 1)
        with self.assertRaises(ValueError):
            LastValue().predict([1], 0)

    def test_smoothing_models_follow_trend_and_seasonality(self) -> None:
        self.assertEqual(ExponentialSmoothing(1).predict([1, 2, 3], 2), [3, 3])
        self.assertEqual(HoltLinear(1, 1).predict([1, 2, 3], 2), [4, 5])
        seasonal = [1, 3, 1, 3] * 2
        model = HoltWintersAdditive(season_length=4, alpha=1, beta=0, gamma=0)
        self.assertEqual(model.predict(seasonal, 4), [1, 3, 1, 3])

    def test_smoothing_parameters_are_bounded(self) -> None:
        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            ExponentialSmoothing(1.1).predict([1, 2], 1)
        with self.assertRaisesRegex(ValueError, "two complete seasons"):
            HoltWintersAdditive(4, 0.3, 0.1, 0.1).predict([1] * 7, 1)


class BoostedTreeTrainingTests(unittest.TestCase):
    def test_fit_uses_available_features_and_timestamp_grouped_holdout(self) -> None:
        definitions = [{"feature_id": "calendar.hour"}, {"feature_id": "calendar.is_weekend"},
                       {"feature_id": "station.capacity"}]
        rows = []
        for index in range(40):
            rows.append({"timestamp": (datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(hours=index)).isoformat(),
                         "location_id": "station-a", "target": "departures", "observed_value": float(10 + index % 8),
                         "features": {"calendar.hour": index % 24, "calendar.is_weekend": index % 2 == 0,
                                      "station.capacity": None}})
        payload = {"artifact_type": "feature_frame", "feature_set_id": "test", "feature_schema_hash": "test-hash",
                   "features": definitions, "rows": rows}
        model = fit_lightgbm(payload, holdout_size=4, n_estimators=12, max_depth=3)
        self.assertEqual(model["feature_ids"], ["calendar.hour", "calendar.is_weekend"])
        self.assertEqual(model["evaluation"]["timestamp_count"], 4)
        self.assertEqual(model["training"]["objective"], "poisson")
        self.assertEqual(len(model["tree_dump"]["tree_info"]), 12)

    def test_xgboost_exports_portable_numeric_trees(self) -> None:
        definitions = [{"feature_id": "calendar.hour"}, {"feature_id": "calendar.is_weekend"},
                       {"feature_id": "station.capacity"}]
        rows = []
        for index in range(40):
            rows.append({"timestamp": (datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(hours=index)).isoformat(),
                         "location_id": "station-a", "target": "departures", "observed_value": float(10 + index % 8),
                         "features": {"calendar.hour": index % 24, "calendar.is_weekend": index % 2 == 0,
                                      "station.capacity": None}})
        payload = {"artifact_type": "feature_frame", "feature_set_id": "test", "feature_schema_hash": "test-hash",
                   "features": definitions, "rows": rows}
        model = fit_xgboost(payload, holdout_size=4, n_estimators=12, max_depth=3)
        self.assertEqual(model["model"], "xgboost")
        self.assertEqual(model["feature_ids"], ["calendar.hour", "calendar.is_weekend"])
        self.assertEqual(model["training"]["objective"], "count:poisson")
        self.assertEqual(len(model["tree_dump"]["tree_info"]), 12)

    def test_catboost_exports_portable_numeric_trees(self) -> None:
        definitions = [{"feature_id": "calendar.hour"}, {"feature_id": "calendar.is_weekend"}]
        rows = [{"timestamp": (datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(hours=i)).isoformat(),
                 "location_id": "station-a", "target": "departures", "observed_value": float(10 + i % 8),
                 "features": {"calendar.hour": i % 24, "calendar.is_weekend": i % 2 == 0}}
                for i in range(40)]
        payload = {"artifact_type": "feature_frame", "feature_set_id": "test", "feature_schema_hash": "test-hash",
                   "features": definitions, "rows": rows}
        model = fit_catboost(payload, holdout_size=4, n_estimators=12, max_depth=3)
        self.assertEqual(model["model"], "catboost")
        self.assertEqual(model["training"]["objective"], "RMSE")
        self.assertEqual(len(model["tree_dump"]["tree_info"]), 12)

        # Verify default parameters stay within bounds (max_depth=6 default leaves 64 * 200 <= 32000)
        default_model = fit_catboost(payload, holdout_size=4, n_estimators=10)
        self.assertEqual(default_model["training"]["max_depth"], 6)
        self.assertLessEqual(default_model["training"]["n_estimators"] * default_model["training"]["leaves_per_tree"], 32000)

    def test_backtest_refits_per_origin_using_only_earlier_timestamps(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "demand.csv"
            config = root / "features.json"
            output = root / "backtest.json"
            config.write_text(json.dumps({
                "schema_version": "1.0.0", "feature_set_id": "lightgbm-backtest",
                "implementation_version": "1", "features": [
                    {"id": "calendar.hour", "kind": "calendar", "field": "hour", "dtype": "integer",
                     "description": "Local target hour", "dependencies": ["target_timestamp", "timezone"],
                     "availability": "known_at_origin", "missing_policy": "fail", "supported_resolutions": ["1h"]},
                    {"id": "demand.lag_1", "kind": "lag", "lag": 1, "dtype": "number",
                     "description": "Previous interval demand", "dependencies": ["historical_demand"],
                     "availability": "observed_before_origin", "missing_policy": "null",
                     "supported_resolutions": ["1h"], "historical_window": 1},
                ]
            }))
            with source.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["timestamp", "location_id", "target", "value", "temporal_resolution", "timezone"])
                for index in range(80):
                    timestamp = (datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(hours=index)).isoformat()
                    for location, adjustment in (("A", 0), ("B", 4)):
                        writer.writerow([timestamp, location, "departures", 12 + index % 7 + adjustment, "1h", "UTC"])
            for backend in ("lightgbm", "xgboost", "catboost"):
                output = root / f"{backend}-backtest.json"
                subprocess.run([sys.executable, "-m", "bikeshare_forecast", f"backtest-{backend}", str(source), str(output),
                                "--config", str(config), "--folds", "2", "--min-train-size", "20",
                                "--n-estimators", "12", "--max-depth", "3"],
                               cwd=repo_root, check=True, capture_output=True, text=True)
                result = json.loads(output.read_text())
                self.assertEqual(result["model"], backend)
                self.assertEqual(result["configuration"]["horizon"], 1)
                self.assertEqual(len(result["evaluations"]), 2)
                for evaluation in result["evaluations"]:
                    self.assertEqual(evaluation["metrics"]["n"], 2)
                    self.assertTrue(all(fold["train_end"] < fold["validation_start"] for fold in evaluation["folds"]))
                    self.assertTrue(all(len(fold["predictions"]) == 1 for fold in evaluation["folds"]))


class EvaluationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = [Observation(datetime(2024, 1, 1, tzinfo=timezone.utc) + timedelta(hours=i), "station-1", "departures", float(i % 24)) for i in range(80)]

    def test_expanding_rolling_origin(self) -> None:
        folds, score = rolling_origin(self.rows, SeasonalNaive(24), horizon=8, folds=3, min_train_size=32)
        self.assertEqual(len(folds), 3)
        self.assertTrue(all(fold.train_end < fold.validation_start for fold in folds))
        self.assertEqual(score["n"], 24)
        self.assertEqual(score["mae"], 0)

    def test_metrics_are_computed_and_zero_denominators_are_null(self) -> None:
        score = metrics([0, 2], [1, 4], [0, 1, 2])
        self.assertEqual(score["mae"], 1.5)
        self.assertEqual(score["rmse"], (2.5) ** 0.5)
        self.assertEqual(score["wape"], 1.5)
        self.assertEqual(score["median_absolute_error"], 1.5)
        self.assertEqual(score["mean_bias"], 1.5)
        self.assertGreater(score["poisson_deviance"], 0)
        self.assertGreater(score["rmsse"], 0)
        self.assertEqual(metrics([0], [1], [2, 2])["wape"], None)
        self.assertEqual(metrics([1], [0], [0, 1])["poisson_deviance"], None)

    def test_forecast_timestamps_follow_observation_interval(self) -> None:
        forecast = make_forecast(self.rows, LastValue(), 2)
        self.assertEqual(forecast[0]["target_timestamp"], "2024-01-04T08:00:00+00:00")

    def test_gap_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing demand"):
            validate_regular([self.rows[0], self.rows[2], self.rows[3]])

    def test_declared_resolution_must_match_elapsed_intervals(self) -> None:
        rows = [Observation(self.rows[0].timestamp, "station-1", "departures", 1, "1h", "UTC"),
                Observation(self.rows[0].timestamp + timedelta(minutes=30), "station-1", "departures", 1, "1h", "UTC")]
        with self.assertRaisesRegex(ValueError, "do not match declared 1h"):
            validate_regular(rows)


class DataTests(unittest.TestCase):
    def test_trip_aggregation_requires_explicit_source_columns_and_does_not_fill_silently(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "trips.csv"
            output = Path(temp) / "demand.csv"
            with source.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["started_at", "origin"])
                writer.writerow(["2024-01-01T00:10:00-05:00", "A"])
                writer.writerow(["2024-01-01T00:20:00-05:00", "A"])
                writer.writerow(["2024-01-01T01:10:00-05:00", "B"])
            summary = aggregate_trips(source, output, "started_at", "origin", "1h", "America/Montreal")
            self.assertEqual(summary["rows_read"], 3)
            observations = read_observations(output)
            self.assertEqual(len(observations), 2)
            self.assertEqual({row.value for row in observations}, {1.0, 2.0})

    def test_optional_zero_fill_makes_series_regular(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "trips.csv"
            output = Path(temp) / "demand.csv"
            source.write_text("started_at,origin\n2024-01-01T00:10:00Z,A\n2024-01-01T02:10:00Z,A\n")
            aggregate_trips(source, output, "started_at", "origin", "1h", fill_missing=True)
            rows = group_series(read_observations(output))["A", "departures"]
            self.assertEqual([row.value for row in rows], [1, 0, 1])
            validate_regular(rows)

    def test_weekly_and_daily_bins_are_local_calendar_boundaries(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "trips.csv"
            output = Path(temp) / "demand.csv"
            source.write_text("started_at,origin\n2024-01-03T12:00:00-05:00,A\n")
            aggregate_trips(source, output, "started_at", "origin", "1d", "America/Montreal")
            row = read_observations(output)[0]
            self.assertEqual(row.timestamp.isoformat(), "2024-01-03T05:00:00+00:00")

    def test_daily_series_and_forecasts_follow_local_midnights_across_dst(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "trips.csv"
            output = Path(temp) / "demand.csv"
            source.write_text(
                "started_at,origin\n"
                "2024-03-09T12:00:00-05:00,A\n"
                "2024-03-10T12:00:00-04:00,A\n"
                "2024-03-11T12:00:00-04:00,A\n"
            )
            aggregate_trips(source, output, "started_at", "origin", "1d", "America/Montreal", fill_missing=True)
            rows = group_series(read_observations(output))["A", "departures"]
            self.assertEqual((rows[2].timestamp - rows[1].timestamp).total_seconds(), 23 * 3600)
            validate_regular(rows)
            point = make_forecast(rows, LastValue(), 1)[0]
            self.assertEqual(point["target_timestamp"], "2024-03-12T04:00:00+00:00")

    def test_fall_back_hour_is_preserved_as_two_distinct_utc_intervals(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "trips.csv"
            output = Path(temp) / "demand.csv"
            source.write_text(
                "started_at,origin\n"
                "2024-11-03T01:15:00-04:00,A\n"
                "2024-11-03T01:15:00-05:00,A\n"
            )
            aggregate_trips(source, output, "started_at", "origin", "1h", "America/Montreal")
            rows = sorted(read_observations(output), key=lambda row: row.timestamp)
            self.assertEqual(len(rows), 2)
            self.assertEqual((rows[1].timestamp - rows[0].timestamp).total_seconds(), 3600)

    def test_arrivals_activity_net_flow_and_city_aggregation(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "trips.csv"
            source.write_text(
                "started,ended,origin,destination\n"
                "2024-01-01T08:10:00Z,2024-01-01T09:20:00Z,A,B\n"
                "2024-01-01T08:40:00Z,2024-01-01T09:40:00Z,B,A\n"
            )
            outputs = {}
            for target in ("arrivals", "total_activity", "net_flow"):
                path = Path(temp) / f"{target}.csv"
                aggregate_trips(
                    source, path, "started", "origin", "1h", "UTC", target=target,
                    end_timestamp_column="ended", destination_column="destination",
                )
                outputs[target] = group_series(read_observations(path))
            self.assertEqual(outputs["arrivals"]["A", "arrivals"][0].value, 1)
            self.assertEqual([row.value for row in outputs["total_activity"]["A", "total_activity"]], [1, 1])
            self.assertEqual([row.value for row in outputs["net_flow"]["A", "net_flow"]], [-1, 1])

            city_path = Path(temp) / "city.csv"
            aggregate_trips(
                source, city_path, "started", None, "1h", "UTC", target="net_flow",
                end_timestamp_column="ended", location_id="city",
            )
            city_rows = group_series(read_observations(city_path))["city", "net_flow"]
            self.assertEqual([row.value for row in city_rows], [-2, 2])
            self.assertEqual(make_forecast(city_rows, LastValue(), 1)[0]["point_prediction"], 2)


class FeatureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.repo_root = Path(__file__).resolve().parents[2]
        self.registry = FeatureRegistry.from_path(self.repo_root / "configs/features/default.json")

    def test_calendar_encodings_are_local_and_repeatable(self) -> None:
        features = compute_features(self.registry, target_timestamp=datetime.fromisoformat("2024-07-01T13:30:00-04:00"),
                                    timezone_name="America/Montreal", history=[], temporal_resolution="1h")
        self.assertEqual(features["calendar.hour"], 13)
        self.assertEqual(features["calendar.day_of_week"], 0)
        self.assertAlmostEqual(features["calendar.hour_sin"], math.sin(2 * math.pi * 13.5 / 24))
        self.assertFalse(features["calendar.is_weekend"])
        self.assertIsNone(features["calendar.is_public_holiday"])
        with_holidays = compute_features(self.registry, target_timestamp=datetime.fromisoformat("2024-07-01T13:30:00-04:00"),
                                         timezone_name="America/Montreal", history=[], temporal_resolution="1h",
                                         holiday_dates={"2024-07-01"})
        self.assertTrue(with_holidays["calendar.is_public_holiday"])

    def test_lag_and_rolling_features_end_strictly_before_target(self) -> None:
        rows = [Observation(datetime(2024, 1, 1, tzinfo=timezone.utc) + timedelta(hours=i), "A", "departures", float(i)) for i in range(200)]
        feature_rows = build_supervised_rows(rows, self.registry)
        row = feature_rows[169]
        self.assertEqual(row.features["demand.lag_1"], 168)
        self.assertEqual(row.features["demand.lag_168"], 1)
        self.assertEqual(row.features["demand.rolling_mean_24"], 156.5)
        self.assertEqual(row.features["demand.trend_24"], 24)
        self.assertIsNone(feature_rows[0].features["demand.lag_1"])
        self.assertEqual(row.observed_value, 169)

    def test_polars_history_transforms_match_reference_and_exclude_target(self) -> None:
        rows = [Observation(datetime(2024, 1, 1, tzinfo=timezone.utc) + timedelta(hours=i), "A", "departures",
                            float((i * 7) % 19)) for i in range(90)]
        output = build_supervised_rows(rows, self.registry)
        for index in (1, 24, 49, 80):
            reference = compute_features(self.registry, target_timestamp=rows[index].timestamp,
                                         timezone_name="UTC", history=[row.value for row in rows[:index]],
                                         temporal_resolution="fixed")
            for feature_id in ("demand.lag_1", "demand.lag_24", "demand.lag_168",
                               "demand.rolling_mean_24", "demand.rolling_median_24", "demand.rolling_std_24",
                               "demand.rolling_min_24", "demand.rolling_max_24", "demand.ewm_mean_24", "demand.trend_24"):
                actual = output[index].features[feature_id]
                expected = reference[feature_id]
                if expected is None:
                    self.assertIsNone(actual, feature_id)
                else:
                    self.assertAlmostEqual(actual, expected, places=11, msg=f"{feature_id} at {index}")

    def test_future_values_do_not_change_prior_feature_rows(self) -> None:
        rows = [Observation(datetime(2024, 1, 1, tzinfo=timezone.utc) + timedelta(hours=i), "A", "departures", float(i)) for i in range(100)]
        changed_future = [*rows[:60], *[Observation(row.timestamp, row.location_id, row.target, 999.0) for row in rows[60:]]]
        before = build_supervised_rows(rows, self.registry)[59]
        after = build_supervised_rows(changed_future, self.registry)[59]
        self.assertEqual(before.features, after.features)

    def test_registry_hash_covers_schema_identity(self) -> None:
        same = FeatureRegistry.from_path(self.repo_root / "configs/features/default.json")
        self.assertEqual(self.registry.schema_hash, same.schema_hash)
        changed = FeatureRegistry("other-feature-set", self.registry.definitions)
        self.assertNotEqual(self.registry.schema_hash, changed.schema_hash)

    def test_feature_outputs_match_shared_cross_language_golden_fixture(self) -> None:
        fixture = json.loads((self.repo_root / "configs/features/golden-parity.json").read_text())
        self.assertEqual(self.registry.schema_hash, fixture["schema_hash"])
        timestamp = datetime.fromisoformat(fixture["target_timestamp"].replace("Z", "+00:00"))
        history = [float(fixture["history_start"] + index) for index in range(fixture["history_length"])]
        features = compute_features(
            self.registry, target_timestamp=timestamp, timezone_name=fixture["timezone"], history=history,
            temporal_resolution=fixture["temporal_resolution"], station_metadata=fixture["station_metadata"],
            holiday_dates=set(fixture["holiday_dates"]),
        )
        for feature_id, expected in fixture["expected"].items():
            if isinstance(expected, float):
                self.assertAlmostEqual(features[feature_id], expected, places=12, msg=feature_id)
            else:
                self.assertEqual(features[feature_id], expected, feature_id)

    def test_feature_cli_writes_hashed_schema_and_rows(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "demand.csv"
            output = Path(temp) / "features.json"
            source.write_text("timestamp,location_id,target,value\n" + "".join(
                f"2024-01-{1 + i // 24:02d}T{i % 24:02d}:00:00+00:00,A,departures,{i}\n" for i in range(30)
            ))
            subprocess.run([sys.executable, "-m", "bikeshare_forecast", "features", str(source), str(output),
                            "--config", str(self.repo_root / "configs/features/default.json")],
                           cwd=self.repo_root, check=True, capture_output=True, text=True)
            artifact = json.loads(output.read_text())
            self.assertEqual(artifact["artifact_type"], "feature_frame")
            self.assertEqual(len(artifact["feature_schema_hash"]), 64)
            self.assertEqual(len(artifact["rows"]), 30)
            self.assertEqual(artifact["rows"][0]["features"]["demand.lag_1"], None)

    def test_linear_train_backtest_and_forecast_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "demand.csv"
            feature_path = Path(temp) / "features.json"
            model_path = Path(temp) / "model.json"
            forecast_path = Path(temp) / "forecast.json"
            backtest_path = Path(temp) / "backtest.json"
            start = datetime(2024, 1, 1, tzinfo=timezone.utc)
            with source.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["timestamp", "location_id", "target", "value", "temporal_resolution", "timezone"])
                for index in range(210):
                    writer.writerow([(start + timedelta(hours=index)).isoformat(), "A", "departures",
                                     index % 24, "1h", "UTC"])
            cli = [sys.executable, "-m", "bikeshare_forecast"]
            subprocess.run([*cli, "features", str(source), str(feature_path)], cwd=self.repo_root, check=True,
                           capture_output=True, text=True)
            subprocess.run([*cli, "train-linear", str(feature_path), str(model_path), "--holdout-size", "24"],
                           cwd=self.repo_root, check=True, capture_output=True, text=True)
            subprocess.run([*cli, "forecast-linear", str(source), str(model_path), str(forecast_path)],
                           cwd=self.repo_root, check=True, capture_output=True, text=True)
            subprocess.run([*cli, "backtest-linear", str(source), str(backtest_path), "--folds", "5",
                            "--min-train-size", "200"], cwd=self.repo_root, check=True, capture_output=True, text=True)

            model = json.loads(model_path.read_text())
            forecasts = json.loads(forecast_path.read_text())
            backtest = json.loads(backtest_path.read_text())
            self.assertEqual(model["artifact_type"], "linear_model")
            self.assertEqual(model["target"], "departures")
            self.assertEqual(len(forecasts["forecasts"]), 1)
            evaluation = backtest["evaluations"][0]
            self.assertEqual(evaluation["metrics"]["n"], 5)
            self.assertTrue(all(fold["train_end"] < fold["validation_start"] for fold in evaluation["folds"]))


class CliIntegrationTests(unittest.TestCase):
    def test_forecast_and_backtest_write_provenanced_artifacts(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "observations.csv"
            source.write_text("timestamp,location_id,target,value\n" + "".join(
                f"2024-01-01T{i:02d}:00:00+00:00,station-1,departures,{i % 24}\n"
                if i < 24 else
                f"2024-01-{1 + i // 24:02d}T{i % 24:02d}:00:00+00:00,station-1,departures,{i % 24}\n"
                for i in range(50)
            ))
            backtest = Path(temp) / "backtest.json"
            forecast = Path(temp) / "forecast.json"
            common = [sys.executable, "-m", "bikeshare_forecast"]
            subprocess.run(common + ["backtest", str(source), str(backtest), "--model", "seasonal_naive",
                                    "--season-length", "24", "--horizon", "2", "--folds", "2", "--min-train-size", "24"],
                           cwd=repo_root, check=True, capture_output=True, text=True)
            subprocess.run(common + ["forecast", str(source), str(forecast), "--model", "seasonal_naive",
                                    "--season-length", "24", "--horizon", "2"],
                           cwd=repo_root, check=True, capture_output=True, text=True)
            evaluated = json.loads(backtest.read_text())
            predicted = json.loads(forecast.read_text())
            self.assertEqual(evaluated["evaluations"][0]["metrics"]["mae"], 0)
            self.assertEqual(evaluated["evaluations"][0]["metrics"]["n"], 4)
            self.assertEqual(len(predicted["forecasts"]), 2)
            self.assertEqual(len(predicted["input_sha256"]), 64)
            self.assertEqual(predicted["configuration"]["horizon"], 2)
            seasonal_mean_forecast = Path(temp) / "seasonal-mean.json"
            subprocess.run(common + ["forecast", str(source), str(seasonal_mean_forecast), "--model",
                                    "historical_seasonal_mean", "--season-length", "24", "--horizon", "2"],
                           cwd=repo_root, check=True, capture_output=True, text=True)
            seasonal_mean = json.loads(seasonal_mean_forecast.read_text())
            self.assertEqual(seasonal_mean["forecasts"][0]["point_prediction"], 2)
            repeated = subprocess.run(common + ["forecast", str(source), str(forecast), "--model", "seasonal_naive",
                                                "--season-length", "24", "--horizon", "2"],
                                     cwd=repo_root, capture_output=True, text=True)
            self.assertNotEqual(repeated.returncode, 0)
            self.assertIn("refusing to overwrite", repeated.stderr)
            subprocess.run(common + ["forecast", str(source), str(forecast), "--model", "seasonal_naive",
                                     "--season-length", "24", "--horizon", "2", "--overwrite"],
                           cwd=repo_root, check=True, capture_output=True, text=True)


if __name__ == "__main__":
    unittest.main()
