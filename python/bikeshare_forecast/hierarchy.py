"""Bottom-up point forecasts using effective-dated station-to-district membership."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Mapping, Sequence
from zoneinfo import ZoneInfo

from .evaluation import make_forecast, metrics
from .models import Forecaster
from .series import Observation, group_series, validate_regular


@dataclass(frozen=True, slots=True)
class Membership:
    station_id: str
    district_id: str
    valid_from: date | None
    valid_to: date | None

    def includes(self, day: date) -> bool:
        return (self.valid_from is None or self.valid_from <= day) and (self.valid_to is None or day < self.valid_to)


def read_memberships(path: str | Path) -> dict[str, tuple[Membership, ...]]:
    grouped: dict[str, list[Membership]] = {}
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"station_id", "district_id", "valid_from", "valid_to"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("membership CSV must have columns: station_id,district_id,valid_from,valid_to")
        for line, row in enumerate(reader, start=2):
            station = (row.get("station_id") or "").strip()
            district = (row.get("district_id") or "").strip()
            try:
                if not station or not district:
                    raise ValueError("station_id and district_id cannot be empty")
                start = _parse_date(row.get("valid_from") or "")
                end = _parse_date(row.get("valid_to") or "")
                if start is not None and end is not None and end <= start:
                    raise ValueError("valid_to must be later than valid_from")
            except ValueError as exc:
                raise ValueError(f"{path}:{line}: {exc}") from exc
            grouped.setdefault(station, []).append(Membership(station, district, start, end))
    if not grouped:
        raise ValueError(f"{path}: no station memberships found")
    result: dict[str, tuple[Membership, ...]] = {}
    for station, memberships in grouped.items():
        ordered = sorted(memberships, key=lambda item: item.valid_from or date.min)
        for previous, current in zip(ordered, ordered[1:]):
            if previous.valid_to is None or current.valid_from is None or current.valid_from < previous.valid_to:
                raise ValueError(f"overlapping or unbounded station membership intervals for station {station!r}")
        result[station] = tuple(ordered)
    return result


def forecast_bottom_up(
    observations: Sequence[Observation], memberships: Mapping[str, Sequence[Membership]],
    model: Forecaster, horizon: int,
) -> list[dict[str, object]]:
    """Forecast station series, then sum those same forecasts into districts and a city total."""
    grouped = group_series(observations)
    if not grouped:
        raise ValueError("no station series supplied")
    targets = {target for _, target in grouped}
    if len(targets) != 1:
        raise ValueError("hierarchical bottom-up forecasts require exactly one target per run")
    station_ids = {location for location, _ in grouped}
    missing = sorted(station_ids - memberships.keys())
    if missing:
        raise ValueError(f"station membership is missing for: {', '.join(missing)}")

    station_points: dict[str, list[dict[str, object]]] = {}
    reference_signature: tuple[datetime, tuple[str, ...], str, str] | None = None
    for (station, _target), rows in sorted(grouped.items()):
        points = make_forecast(rows, model, horizon)
        signature = (rows[-1].timestamp, tuple(str(point["target_timestamp"]) for point in points),
                     rows[-1].temporal_resolution, rows[-1].timezone_name)
        if reference_signature is None:
            reference_signature = signature
        elif signature != reference_signature:
            raise ValueError("all station series must share the same origin, target timestamps, resolution, and timezone")
        station_points[station] = points

    assert reference_signature is not None
    target = next(iter(targets))
    timezone_name = next(iter(grouped.values()))[-1].timezone_name
    local_zone = ZoneInfo(timezone_name)
    result: list[dict[str, object]] = []
    for station, points in station_points.items():
        result.extend({"location_id": station, "target": target, "spatial_resolution": "station",
                       "hierarchy_method": "bottom_up", **point} for point in points)

    for horizon_index in range(horizon):
        timestamp_text = str(next(iter(station_points.values()))[horizon_index]["target_timestamp"])
        timestamp = datetime.fromisoformat(timestamp_text)
        local_day = timestamp.astimezone(local_zone).date()
        district_sums: dict[str, float] = {}
        for station, points in station_points.items():
            applicable = [item for item in memberships[station] if item.includes(local_day)]
            if len(applicable) != 1:
                raise ValueError(f"station {station!r} has {len(applicable)} district memberships on {local_day.isoformat()}")
            district = applicable[0].district_id
            district_sums[district] = district_sums.get(district, 0.0) + float(points[horizon_index]["point_prediction"])
        base = dict(next(iter(station_points.values()))[horizon_index])
        for district, prediction in sorted(district_sums.items()):
            result.append({"location_id": f"district:{district}", "target": target,
                           "spatial_resolution": "district", "hierarchy_method": "bottom_up",
                           **base, "point_prediction": prediction})
        result.append({"location_id": "city:network", "target": target, "spatial_resolution": "city",
                       "hierarchy_method": "bottom_up", **base,
                       "point_prediction": sum(district_sums.values())})
    return result


def forecast_top_down(
    observations: Sequence[Observation], memberships: Mapping[str, Sequence[Membership]],
    model: Forecaster, horizon: int, allocation_window: int = 168,
) -> list[dict[str, object]]:
    """Forecast the network total, then allocate it by trailing station demand shares."""
    if allocation_window < 1:
        raise ValueError("allocation window must be positive")
    grouped = group_series(observations)
    if not grouped:
        raise ValueError("no station series supplied")
    targets = {target for _, target in grouped}
    if len(targets) != 1:
        raise ValueError("hierarchical top-down forecasts require exactly one target per run")
    target = next(iter(targets))
    if target == "net_flow":
        raise ValueError("top-down proportion allocation is undefined for signed net_flow targets")
    station_ids = {location for location, _ in grouped}
    missing = sorted(station_ids - memberships.keys())
    if missing:
        raise ValueError(f"station membership is missing for: {', '.join(missing)}")
    signatures = []
    for rows in grouped.values():
        interval = validate_regular(rows)
        signatures.append((rows[-1].timestamp, tuple(row.timestamp for row in rows), interval,
                           rows[-1].temporal_resolution, rows[-1].timezone_name))
    if any(signature != signatures[0] for signature in signatures[1:]):
        raise ValueError("all station series must share aligned timestamps, resolution, and timezone")

    first_rows = next(iter(grouped.values()))
    city_rows = [Observation(timestamp=first_rows[index].timestamp, location_id="city:network", target=target,
                             value=sum(rows[index].value for rows in grouped.values()),
                             temporal_resolution=first_rows[index].temporal_resolution,
                             timezone_name=first_rows[index].timezone_name)
                 for index in range(len(first_rows))]
    city_points = make_forecast(city_rows, model, horizon)
    history_start = max(0, len(first_rows) - allocation_window)
    historical_totals = {station: sum(row.value for row in rows[history_start:]) for (station, _), rows in grouped.items()}
    zone = ZoneInfo(first_rows[-1].timezone_name)
    result: list[dict[str, object]] = []

    for horizon_index, city_point in enumerate(city_points):
        target_time = datetime.fromisoformat(str(city_point["target_timestamp"]))
        local_day = target_time.astimezone(zone).date()
        active: dict[str, str] = {}
        for station in station_ids:
            applicable = [item for item in memberships[station] if item.includes(local_day)]
            if len(applicable) != 1:
                raise ValueError(f"station {station!r} has {len(applicable)} district memberships on {local_day.isoformat()}")
            active[station] = applicable[0].district_id
        weight_total = sum(historical_totals[station] for station in active)
        equal_fallback = weight_total == 0
        if equal_fallback:
            shares = {station: 1 / len(active) for station in active}
        else:
            shares = {station: historical_totals[station] / weight_total for station in active}
        district_sums: dict[str, float] = {}
        for station, district in sorted(active.items()):
            allocation = float(city_point["point_prediction"]) * shares[station]
            district_sums[district] = district_sums.get(district, 0.0) + allocation
            result.append({"location_id": station, "target": target, "spatial_resolution": "station",
                           "hierarchy_method": "top_down", "allocation_weight": shares[station],
                           "allocation_fallback": "equal_share_zero_history" if equal_fallback else None,
                           **city_point, "point_prediction": allocation})
        for district, prediction in sorted(district_sums.items()):
            result.append({"location_id": f"district:{district}", "target": target,
                           "spatial_resolution": "district", "hierarchy_method": "top_down",
                           **city_point, "point_prediction": prediction})
        result.append({"location_id": "city:network", "target": target, "spatial_resolution": "city",
                       "hierarchy_method": "top_down", **city_point})
    return result


def backtest_hierarchical(
    observations: Sequence[Observation], memberships: Mapping[str, Sequence[Membership]],
    model: Forecaster, *, horizon: int, folds: int, min_train_size: int,
    method: str = "bottom_up", allocation_window: int = 168,
) -> list[dict[str, object]]:
    """Evaluate station, district, and city forecasts on identical expanding rolling origins."""
    if horizon < 1 or folds < 1 or min_train_size < 2:
        raise ValueError("horizon and folds must be positive; min_train_size must be at least 2")
    if method not in {"bottom_up", "top_down"}:
        raise ValueError("hierarchy method must be bottom_up or top_down")
    if allocation_window < 1:
        raise ValueError("allocation window must be positive")
    grouped = group_series(observations)
    if not grouped:
        raise ValueError("no station series supplied")
    targets = {target for _, target in grouped}
    if len(targets) != 1:
        raise ValueError("hierarchical backtests require exactly one target per run")
    station_ids = {location for location, _ in grouped}
    missing = sorted(station_ids - memberships.keys())
    if missing:
        raise ValueError(f"station membership is missing for: {', '.join(missing)}")
    timestamps_by_series = []
    for rows in grouped.values():
        validate_regular(rows)
        timestamps_by_series.append(tuple(row.timestamp for row in rows))
    if any(timestamps != timestamps_by_series[0] for timestamps in timestamps_by_series[1:]):
        raise ValueError("all station series must have identical timestamps for comparable hierarchical evaluation")

    timestamps = timestamps_by_series[0]
    first_origin = max(min_train_size, len(timestamps) - folds * horizon)
    origins = list(range(first_origin, len(timestamps), horizon))[:folds]
    if not origins:
        raise ValueError(f"need at least {min_train_size + 1} aligned station timestamps")
    timezone_name = next(iter(grouped.values()))[-1].timezone_name
    local_zone = ZoneInfo(timezone_name)
    target = next(iter(targets))
    accumulators: dict[tuple[str, str], dict[str, object]] = {}

    for origin in origins:
        end = min(origin + horizon, len(timestamps))
        training_observations = [row for rows in grouped.values() for row in rows[:origin]]
        if method == "bottom_up":
            predictions = forecast_bottom_up(training_observations, memberships, model, end - origin)
        else:
            predictions = forecast_top_down(training_observations, memberships, model, end - origin,
                                            allocation_window=allocation_window)
        predictions_by_time: dict[str, dict[tuple[str, str], float]] = {}
        for point in predictions:
            key = (str(point["spatial_resolution"]), str(point["location_id"]))
            predictions_by_time.setdefault(str(point["target_timestamp"]), {})[key] = float(point["point_prediction"])

        training_values = _aggregate_history(grouped, memberships, origin, local_zone)
        fold_actuals: dict[tuple[str, str], list[float]] = {}
        fold_predictions: dict[tuple[str, str], list[float]] = {}
        fold_times: dict[tuple[str, str], list[datetime]] = {}
        for index in range(origin, end):
            actual_by_key = _aggregate_at_index(grouped, memberships, index, local_zone)
            timestamp_text = timestamps[index].isoformat()
            predicted_by_key = predictions_by_time.get(timestamp_text)
            if predicted_by_key is None or set(predicted_by_key) != set(actual_by_key):
                raise ValueError(f"forecast and actual hierarchy differ at {timestamp_text}")
            for key, actual in actual_by_key.items():
                fold_actuals.setdefault(key, []).append(actual)
                fold_predictions.setdefault(key, []).append(predicted_by_key[key])
                fold_times.setdefault(key, []).append(timestamps[index])

        for key, actuals in fold_actuals.items():
            predictions_for_key = fold_predictions[key]
            times = fold_times[key]
            accumulator = accumulators.setdefault(key, {"actuals": [], "predictions": [], "folds": [],
                                                         "scale_abs_sum": 0.0, "scale_sq_sum": 0.0,
                                                         "scale_weight": 0})
            accumulator["actuals"].extend(actuals)
            accumulator["predictions"].extend(predictions_for_key)
            train = training_values.get(key, [])
            differences = [train[i] - train[i - 1] for i in range(1, len(train))
                           if train[i] is not None and train[i - 1] is not None]
            scale_abs = sum(abs(value) for value in differences) / len(differences) if differences else 0.0
            scale_sq = sum(value * value for value in differences) / len(differences) if differences else 0.0
            weight = len(actuals)
            accumulator["scale_abs_sum"] += scale_abs * weight
            accumulator["scale_sq_sum"] += scale_sq * weight
            accumulator["scale_weight"] += weight
            accumulator["folds"].append({"origin_index": origin, "train_start": timestamps[0].isoformat(),
                                          "train_end": timestamps[origin - 1].isoformat(),
                                          "validation_start": times[0].isoformat(),
                                          "validation_end": times[-1].isoformat(),
                                          "target_timestamps": [item.isoformat() for item in times],
                                          "actuals": actuals, "predictions": predictions_for_key})

    results: list[dict[str, object]] = []
    for (spatial_resolution, location_id), accumulator in sorted(accumulators.items()):
        weight = int(accumulator["scale_weight"])
        abs_scale = float(accumulator["scale_abs_sum"]) / weight if weight else 0.0
        sq_scale = float(accumulator["scale_sq_sum"]) / weight if weight else 0.0
        results.append({"location_id": location_id, "spatial_resolution": spatial_resolution, "target": target,
                        "hierarchy_method": method,
                        "metrics": metrics(accumulator["actuals"], accumulator["predictions"], (),
                                            mase_scale_override=abs_scale, rmsse_scale_override=sq_scale),
                        "folds": accumulator["folds"]})
    return results


def backtest_bottom_up(
    observations: Sequence[Observation], memberships: Mapping[str, Sequence[Membership]],
    model: Forecaster, *, horizon: int, folds: int, min_train_size: int,
) -> list[dict[str, object]]:
    """Compatibility wrapper for bottom-up hierarchical evaluation."""
    return backtest_hierarchical(observations, memberships, model, horizon=horizon, folds=folds,
                                 min_train_size=min_train_size, method="bottom_up")


def _aggregate_history(
    grouped: Mapping[tuple[str, str], Sequence[Observation]], memberships: Mapping[str, Sequence[Membership]],
    stop: int, local_zone: ZoneInfo,
) -> dict[tuple[str, str], list[float | None]]:
    snapshots = []
    for index in range(stop):
        snapshots.append(_aggregate_at_index(grouped, memberships, index, local_zone))
    keys = {key for snapshot in snapshots for key in snapshot}
    return {key: [snapshot.get(key) for snapshot in snapshots] for key in keys}


def _aggregate_at_index(
    grouped: Mapping[tuple[str, str], Sequence[Observation]], memberships: Mapping[str, Sequence[Membership]],
    index: int, local_zone: ZoneInfo,
) -> dict[tuple[str, str], float]:
    timestamp = next(iter(grouped.values()))[index].timestamp
    local_day = timestamp.astimezone(local_zone).date()
    aggregates: dict[tuple[str, str], float] = {}
    city_total = 0.0
    for (station, _), rows in grouped.items():
        applicable = [item for item in memberships[station] if item.includes(local_day)]
        if len(applicable) != 1:
            raise ValueError(f"station {station!r} has {len(applicable)} district memberships on {local_day.isoformat()}")
        value = rows[index].value
        aggregates[("station", station)] = value
        key = ("district", f"district:{applicable[0].district_id}")
        aggregates[key] = aggregates.get(key, 0.0) + value
        city_total += value
    aggregates[("city", "city:network")] = city_total
    return aggregates


def _parse_date(value: str) -> date | None:
    if not value.strip():
        return None
    try:
        parsed = date.fromisoformat(value.strip())
    except ValueError as exc:
        raise ValueError("membership dates must use YYYY-MM-DD or be blank for an open boundary") from exc
    return parsed
