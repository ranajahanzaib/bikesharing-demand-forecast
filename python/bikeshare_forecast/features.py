"""Versioned, origin-safe feature definitions for bike-share demand."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any, Mapping, Sequence
from zoneinfo import ZoneInfo

import polars as pl

from .series import Observation, validate_regular

SUPPORTED_KINDS = {"calendar", "holiday", "lag", "rolling", "ewm", "trend", "station"}
SUPPORTED_TEMPORAL_RESOLUTIONS = {"15m", "30m", "1h", "1d", "1w", "fixed"}


@dataclass(frozen=True, slots=True)
class FeatureDefinition:
    feature_id: str
    kind: str
    dtype: str
    description: str
    dependencies: tuple[str, ...]
    availability: str
    missing_policy: str
    supported_resolutions: tuple[str, ...]
    historical_window: int
    implementation_version: str
    parameters: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_id": self.feature_id,
            "kind": self.kind,
            "dtype": self.dtype,
            "description": self.description,
            "dependencies": list(self.dependencies),
            "availability": self.availability,
            "missing_policy": self.missing_policy,
            "supported_resolutions": list(self.supported_resolutions),
            "required_historical_window": self.historical_window,
            "implementation_version": self.implementation_version,
            "parameters": dict(self.parameters),
        }


class FeatureRegistry:
    def __init__(self, feature_set_id: str, definitions: Sequence[FeatureDefinition], implementation_version: str = "1"):
        if not feature_set_id.strip():
            raise ValueError("feature_set_id cannot be empty")
        ids = [definition.feature_id for definition in definitions]
        if len(ids) != len(set(ids)):
            raise ValueError("feature identifiers must be unique")
        for definition in definitions:
            if not definition.feature_id.strip() or definition.kind not in SUPPORTED_KINDS:
                raise ValueError(f"invalid feature definition {definition.feature_id!r}")
            if definition.missing_policy not in {"null", "zero", "fail"}:
                raise ValueError(f"unsupported missing-value policy for {definition.feature_id}")
            if definition.historical_window < 0:
                raise ValueError(f"historical window cannot be negative for {definition.feature_id}")
            if definition.availability not in {"known_at_origin", "observed_before_origin"}:
                raise ValueError(f"unsupported availability assumption for {definition.feature_id}")
            if not set(definition.supported_resolutions).issubset(SUPPORTED_TEMPORAL_RESOLUTIONS):
                raise ValueError(f"unsupported temporal resolution in {definition.feature_id}")
        self.feature_set_id = feature_set_id
        self.implementation_version = implementation_version
        self.definitions = tuple(definitions)
        canonical = json.dumps({"feature_set_id": feature_set_id, "implementation_version": implementation_version,
                                "features": [item.to_dict() for item in self.definitions]}, sort_keys=True, separators=(",", ":"))
        self.schema_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @classmethod
    def from_path(cls, path: str | Path) -> FeatureRegistry:
        try:
            document = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"could not read feature configuration {path}: {exc}") from exc
        if document.get("schema_version") != "1.0.0" or not isinstance(document.get("features"), list):
            raise ValueError("feature configuration must use schema_version 1.0.0 and include a features array")
        definitions = []
        for raw in document["features"]:
            fixed = {"id", "kind", "dtype", "description", "dependencies", "availability", "missing_policy", "supported_resolutions"}
            if not fixed.issubset(raw):
                raise ValueError("each feature requires id, kind, dtype, description, dependencies, availability, missing_policy, and supported_resolutions")
            parameters = {key: value for key, value in raw.items() if key not in fixed | {"historical_window", "implementation_version"}}
            definitions.append(FeatureDefinition(
                feature_id=raw["id"], kind=raw["kind"], dtype=raw["dtype"], description=raw["description"],
                dependencies=tuple(raw["dependencies"]), availability=raw["availability"],
                missing_policy=raw["missing_policy"], supported_resolutions=tuple(raw["supported_resolutions"]),
                historical_window=int(raw.get("historical_window", 0)),
                implementation_version=str(document.get("implementation_version", "1")), parameters=parameters,
            ))
        return cls(str(document.get("feature_set_id", "")), definitions, str(document.get("implementation_version", "1")))

    def describe(self) -> list[dict[str, Any]]:
        return [definition.to_dict() for definition in self.definitions]


@dataclass(frozen=True, slots=True)
class FeatureRow:
    timestamp: datetime
    location_id: str
    target: str
    observed_value: float
    features: Mapping[str, Any]


def compute_features(
    registry: FeatureRegistry,
    *,
    target_timestamp: datetime,
    timezone_name: str,
    history: Sequence[float],
    temporal_resolution: str = "fixed",
    station_metadata: Mapping[str, Any] | None = None,
    holiday_dates: set[str] | None = None,
    precomputed_history_features: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if target_timestamp.tzinfo is None:
        raise ValueError("target_timestamp must include a timezone offset")
    if temporal_resolution not in SUPPORTED_TEMPORAL_RESOLUTIONS:
        raise ValueError(f"unsupported temporal resolution {temporal_resolution!r}")
    local = target_timestamp.astimezone(ZoneInfo(timezone_name))
    hour_fraction = local.hour + local.minute / 60 + local.second / 3600
    weekday_fraction = local.weekday() + (hour_fraction / 24)
    calendar = {
        "hour": local.hour,
        "weekday": local.weekday(),
        "day": local.day,
        "month": local.month,
        "quarter": (local.month - 1) // 3 + 1,
        "is_weekend": local.weekday() >= 5,
        "hour_sin": math.sin(2 * math.pi * hour_fraction / 24),
        "hour_cos": math.cos(2 * math.pi * hour_fraction / 24),
        "weekday_sin": math.sin(2 * math.pi * weekday_fraction / 7),
        "weekday_cos": math.cos(2 * math.pi * weekday_fraction / 7),
    }
    values: dict[str, Any] = {}
    for definition in registry.definitions:
        if temporal_resolution not in definition.supported_resolutions:
            values[definition.feature_id] = _missing(definition, f"not supported at {temporal_resolution}")
            continue
        if precomputed_history_features is not None and definition.feature_id in precomputed_history_features:
            result = precomputed_history_features[definition.feature_id]
            values[definition.feature_id] = _missing(definition, "input unavailable") if result is None else result
            continue
        kind = definition.kind
        if kind == "calendar":
            result = calendar.get(str(definition.parameters.get("field")))
        elif kind == "holiday":
            result = None if holiday_dates is None else local.date().isoformat() in holiday_dates
        elif kind == "station":
            result = (station_metadata or {}).get(str(definition.parameters.get("field")))
        elif kind == "lag":
            lag = _positive_integer(definition.parameters.get("lag"), definition.feature_id)
            result = history[-lag] if len(history) >= lag else None
        elif kind == "rolling":
            window = _positive_integer(definition.parameters.get("window"), definition.feature_id)
            sample = list(history[-window:]) if len(history) >= window else []
            result = _rolling_statistic(sample, str(definition.parameters.get("statistic"))) if sample else None
        elif kind == "ewm":
            span = _positive_integer(definition.parameters.get("span"), definition.feature_id)
            result = _ewm(list(history[-span:])) if len(history) >= span else None
        elif kind == "trend":
            window = _positive_integer(definition.parameters.get("window"), definition.feature_id)
            if len(history) >= 2 * window:
                previous = history[-2 * window : -window]
                recent = history[-window:]
                result = mean(recent) - mean(previous)
            else:
                result = None
        else:
            raise ValueError(f"no runtime implementation for feature kind {kind!r}")
        values[definition.feature_id] = _missing(definition, "input unavailable") if result is None else result
    return values


def build_supervised_rows(
    rows: Sequence[Observation], registry: FeatureRegistry, *,
    station_metadata: Mapping[str, Mapping[str, Any]] | None = None,
    holiday_dates: set[str] | None = None,
) -> list[FeatureRow]:
    """Build one-step training rows; feature history always ends before its target row."""
    if not rows:
        return []
    if len(rows) > 1:
        validate_regular(list(rows))
    if any(row.location_id != rows[0].location_id or row.target != rows[0].target for row in rows):
        raise ValueError("feature rows must contain a single location and target series")
    resolution = rows[0].temporal_resolution
    timezone_name = rows[0].timezone_name
    history_features = _polars_history_features(rows, registry)
    output = []
    for index, row in enumerate(rows):
        features = compute_features(
            registry, target_timestamp=row.timestamp, timezone_name=timezone_name,
            history=[], temporal_resolution=resolution,
            station_metadata=(station_metadata or {}).get(row.location_id), holiday_dates=holiday_dates,
            precomputed_history_features=history_features[index],
        )
        output.append(FeatureRow(row.timestamp, row.location_id, row.target, row.value, features))
    return output


def _polars_history_features(rows: Sequence[Observation], registry: FeatureRegistry) -> list[dict[str, Any]]:
    """Compute historical-demand transforms as vectorized Polars expressions over one regular series."""
    definitions = [definition for definition in registry.definitions
                   if definition.kind in {"lag", "rolling", "ewm", "trend"}]
    if not definitions:
        return [{} for _ in rows]
    values = pl.DataFrame({"value": [row.value for row in rows]})
    expressions: list[pl.Expr] = []
    for definition in definitions:
        parameters = definition.parameters
        if definition.kind == "lag":
            lag = _positive_integer(parameters.get("lag"), definition.feature_id)
            expression = pl.col("value").shift(lag)
        elif definition.kind == "rolling":
            window = _positive_integer(parameters.get("window"), definition.feature_id)
            statistic = str(parameters.get("statistic"))
            history = pl.col("value").shift(1)
            if statistic == "mean":
                expression = history.rolling_mean(window_size=window, min_samples=window)
            elif statistic == "median":
                expression = history.rolling_median(window_size=window, min_samples=window)
            elif statistic == "std":
                expression = history.rolling_std(window_size=window, min_samples=window, ddof=0)
            elif statistic == "min":
                expression = history.rolling_min(window_size=window, min_samples=window)
            elif statistic == "max":
                expression = history.rolling_max(window_size=window, min_samples=window)
            else:
                raise ValueError(f"unsupported rolling statistic {statistic!r}")
        elif definition.kind == "ewm":
            span = _positive_integer(parameters.get("span"), definition.feature_id)
            alpha = 2 / (span + 1)
            terms = []
            for lag in range(1, span + 1):
                weight = (1 - alpha) ** (span - 1) if lag == span else alpha * (1 - alpha) ** (lag - 1)
                terms.append(pl.col("value").shift(lag) * weight)
            expression = terms[0]
            for term in terms[1:]:
                expression = expression + term
        else:
            window = _positive_integer(parameters.get("window"), definition.feature_id)
            recent = pl.col("value").shift(1).rolling_mean(window_size=window, min_samples=window)
            previous = pl.col("value").shift(window + 1).rolling_mean(window_size=window, min_samples=window)
            expression = recent - previous
        expressions.append(expression.alias(definition.feature_id))
    columns = values.select(expressions).to_dict(as_series=False)
    return [{definition.feature_id: columns[definition.feature_id][index] for definition in definitions}
            for index in range(len(rows))]


def _positive_integer(value: Any, feature_id: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"feature {feature_id} requires a positive integer parameter")
    return value


def _rolling_statistic(values: Sequence[float], statistic: str) -> float:
    if statistic == "mean":
        return sum(values) / len(values)
    if statistic == "median":
        ordered = sorted(values)
        middle = len(ordered) // 2
        return ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2
    if statistic == "std":
        average = sum(values) / len(values)
        return (sum((value - average) ** 2 for value in values) / len(values)) ** 0.5
    if statistic == "min":
        return min(values)
    if statistic == "max":
        return max(values)
    raise ValueError(f"unsupported rolling statistic {statistic!r}")


def _ewm(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("EWM requires at least one value")
    alpha = 2 / (len(values) + 1)
    result = values[0]
    for value in values[1:]:
        result = alpha * value + (1 - alpha) * result
    return result


def _missing(definition: FeatureDefinition, reason: str) -> None | float:
    if definition.missing_policy == "null":
        return None
    if definition.missing_policy == "zero":
        return 0.0
    raise ValueError(f"feature {definition.feature_id} unavailable: {reason}")
