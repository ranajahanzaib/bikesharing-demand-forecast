from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bikeshare_forecast.hierarchy import Membership, backtest_bottom_up, backtest_hierarchical, forecast_bottom_up, forecast_top_down, read_memberships
from bikeshare_forecast.models import LastValue
from bikeshare_forecast.series import Observation


class HierarchyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = []
        start = datetime(2024, 1, 2, 1, tzinfo=timezone.utc)
        for station, values in (("station-a", [1, 2, 3]), ("station-b", [10, 20, 30])):
            self.rows.extend(Observation(start + timedelta(hours=index), station, "departures", value,
                                         "fixed", "America/Montreal")
                             for index, value in enumerate(values))

    def test_bottom_up_forecasts_sum_and_respect_effective_district_dates(self) -> None:
        memberships = {
            "station-a": (
                _membership("station-a", "west", None, "2024-01-02"),
                _membership("station-a", "east", "2024-01-02", None),
            ),
            "station-b": (_membership("station-b", "north", None, None),),
        }
        forecasts = forecast_bottom_up(self.rows, memberships, LastValue(), 3)
        by_group: dict[tuple[str, str], list[dict[str, object]]] = {}
        for point in forecasts:
            by_group.setdefault((point["spatial_resolution"], point["location_id"]), []).append(point)
        city = by_group["city", "city:network"]
        self.assertEqual([point["point_prediction"] for point in city], [33, 33, 33])
        self.assertEqual(by_group["district", "district:west"][0]["point_prediction"], 3)
        self.assertEqual([point["point_prediction"] for point in by_group["district", "district:east"]], [3, 3])
        for index, city_point in enumerate(city):
            district_total = sum(point["point_prediction"] for (level, _), points in by_group.items() if level == "district"
                                 for point in points if point["target_timestamp"] == city_point["target_timestamp"])
            self.assertEqual(city_point["point_prediction"], district_total)

    def test_rejects_incomparable_origins_and_missing_mapping(self) -> None:
        memberships = {"station-a": (_membership("station-a", "west", None, None),)}
        with self.assertRaisesRegex(ValueError, "missing for"):
            forecast_bottom_up(self.rows, memberships, LastValue(), 1)
        shifted = [row for row in self.rows if not (row.location_id == "station-b" and row.value == 30)]
        memberships["station-b"] = (_membership("station-b", "north", None, None),)
        with self.assertRaisesRegex(ValueError, "share the same origin"):
            forecast_bottom_up(shifted, memberships, LastValue(), 1)

    def test_top_down_allocates_network_forecast_using_training_window_shares(self) -> None:
        observations = []
        start = datetime(2024, 1, 1, tzinfo=timezone.utc)
        for station, values in (("station-a", [10, 10, 0]), ("station-b", [0, 0, 10])):
            observations.extend(Observation(start + timedelta(hours=index), station, "departures", value,
                                            "1h", "UTC") for index, value in enumerate(values))
        memberships = {"station-a": (_membership("station-a", "west", None, None),),
                       "station-b": (_membership("station-b", "east", None, None),)}
        points = forecast_top_down(observations, memberships, LastValue(), 2, allocation_window=2)
        stations = {point["location_id"]: point["point_prediction"] for point in points
                    if point["spatial_resolution"] == "station" and point["horizon"] == 1}
        city = next(point["point_prediction"] for point in points
                    if point["spatial_resolution"] == "city" and point["horizon"] == 1)
        self.assertEqual(stations, {"station-a": 5, "station-b": 5})
        self.assertEqual(city, 10)
        zero_rows = [Observation(row.timestamp, row.location_id, row.target, 0, row.temporal_resolution, row.timezone_name)
                     for row in observations]
        zero_points = forecast_top_down(zero_rows, memberships, LastValue(), 1, allocation_window=2)
        shares = [point["allocation_weight"] for point in zero_points if point["spatial_resolution"] == "station"]
        self.assertEqual(shares, [0.5, 0.5])
        self.assertTrue(all(point["allocation_fallback"] == "equal_share_zero_history"
                            for point in zero_points if point["spatial_resolution"] == "station"))
        net_flow = [Observation(row.timestamp, row.location_id, "net_flow", row.value, row.temporal_resolution, row.timezone_name)
                    for row in observations]
        with self.assertRaisesRegex(ValueError, "undefined for signed net_flow"):
            forecast_top_down(net_flow, memberships, LastValue(), 1)

    def test_membership_reader_rejects_overlapping_periods(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "membership.csv"
            path.write_text("station_id,district_id,valid_from,valid_to\n"
                            "a,west,2024-01-01,2024-02-01\n"
                            "a,east,2024-01-31,\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "overlapping"):
                read_memberships(path)

    def test_hierarchical_backtest_uses_common_origins_and_coherent_city_totals(self) -> None:
        observations = []
        start = datetime(2024, 1, 1, tzinfo=timezone.utc)
        for station, offset in (("station-a", 0), ("station-b", 10)):
            observations.extend(Observation(start + timedelta(hours=index), station, "departures", offset + index,
                                            "1h", "UTC") for index in range(12))
        memberships = {"station-a": (_membership("station-a", "west", None, None),),
                       "station-b": (_membership("station-b", "east", None, None),)}
        evaluations = backtest_bottom_up(observations, memberships, LastValue(), horizon=2, folds=2, min_train_size=4)
        city = next(row for row in evaluations if row["spatial_resolution"] == "city")
        self.assertEqual(city["metrics"]["n"], 4)
        self.assertEqual(len(city["folds"]), 2)
        self.assertTrue(all(fold["train_end"] < fold["validation_start"] for fold in city["folds"]))
        self.assertEqual(city["folds"][0]["predictions"], [24, 24])
        self.assertEqual(city["folds"][0]["actuals"], [26, 28])

    def test_top_down_backtest_refits_allocation_shares_at_each_origin(self) -> None:
        observations = []
        start = datetime(2024, 1, 1, tzinfo=timezone.utc)
        for station, offset in (("station-a", 0), ("station-b", 10)):
            observations.extend(Observation(start + timedelta(hours=index), station, "departures", offset + index,
                                            "1h", "UTC") for index in range(12))
        memberships = {"station-a": (_membership("station-a", "west", None, None),),
                       "station-b": (_membership("station-b", "east", None, None),)}
        baseline = backtest_hierarchical(observations, memberships, LastValue(), horizon=2, folds=2,
                                         min_train_size=4, method="top_down", allocation_window=3)
        altered = [Observation(row.timestamp, row.location_id, row.target,
                               row.value + (1000 if row.timestamp >= start + timedelta(hours=8) else 0),
                               row.temporal_resolution, row.timezone_name) for row in observations]
        future_changed = backtest_hierarchical(altered, memberships, LastValue(), horizon=2, folds=2,
                                               min_train_size=4, method="top_down", allocation_window=3)
        baseline_city = next(row for row in baseline if row["spatial_resolution"] == "city")
        changed_city = next(row for row in future_changed if row["spatial_resolution"] == "city")
        self.assertEqual(baseline_city["hierarchy_method"], "top_down")
        self.assertEqual(baseline_city["folds"][0]["predictions"], changed_city["folds"][0]["predictions"])
        self.assertEqual(baseline_city["folds"][0]["predictions"], [24, 24])

    def test_cli_emits_hashed_hierarchical_artifact(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            demand = base / "demand.csv"
            membership = base / "membership.csv"
            output = base / "forecast.json"
            with demand.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["timestamp", "location_id", "target", "value", "temporal_resolution", "timezone"])
                for row in self.rows:
                    writer.writerow([row.timestamp.isoformat(), row.location_id, row.target, row.value,
                                     row.temporal_resolution, row.timezone_name])
            membership.write_text("station_id,district_id,valid_from,valid_to\nstation-a,west,,\nstation-b,north,,\n", encoding="utf-8")
            subprocess.run([sys.executable, "-m", "bikeshare_forecast", "forecast-hierarchy", str(demand),
                            str(membership), str(output), "--model", "last_value", "--horizon", "2"],
                           cwd=repo_root, check=True, capture_output=True, text=True)
            artifact = json.loads(output.read_text())
            self.assertEqual(artifact["hierarchy_method"], "bottom_up")
            self.assertEqual(len(artifact["input_sha256"]), 64)
            self.assertEqual(len(artifact["membership_sha256"]), 64)
            self.assertEqual([p["point_prediction"] for p in artifact["forecasts"] if p["spatial_resolution"] == "city"], [33, 33])
            top_down_output = base / "top-down.json"
            subprocess.run([sys.executable, "-m", "bikeshare_forecast", "forecast-hierarchy", str(demand),
                            str(membership), str(top_down_output), "--model", "last_value", "--horizon", "2",
                            "--method", "top_down", "--allocation-window", "2"],
                           cwd=repo_root, check=True, capture_output=True, text=True)
            top_down = json.loads(top_down_output.read_text())
            self.assertEqual(top_down["hierarchy_method"], "top_down")
            evaluation_output = base / "hierarchical-evaluation.json"
            subprocess.run([sys.executable, "-m", "bikeshare_forecast", "backtest-hierarchy", str(demand),
                            str(membership), str(evaluation_output), "--model", "last_value", "--horizon", "1",
                            "--folds", "1", "--min-train-size", "2"],
                           cwd=repo_root, check=True, capture_output=True, text=True)
            evaluation = json.loads(evaluation_output.read_text())
            self.assertEqual(evaluation["artifact_type"], "hierarchical_evaluation")
            self.assertTrue(any(row["spatial_resolution"] == "city" for row in evaluation["evaluations"]))
            top_down_evaluation_output = base / "top-down-evaluation.json"
            subprocess.run([sys.executable, "-m", "bikeshare_forecast", "backtest-hierarchy", str(demand),
                            str(membership), str(top_down_evaluation_output), "--model", "last_value", "--horizon", "1",
                            "--folds", "1", "--min-train-size", "2", "--method", "top_down",
                            "--allocation-window", "2"],
                           cwd=repo_root, check=True, capture_output=True, text=True)
            top_down_evaluation = json.loads(top_down_evaluation_output.read_text())
            self.assertEqual(top_down_evaluation["hierarchy_method"], "top_down")


def _membership(station: str, district: str, start: str | None, end: str | None):
    return Membership(station, district, date.fromisoformat(start) if start else None,
                      date.fromisoformat(end) if end else None)


if __name__ == "__main__":
    unittest.main()
