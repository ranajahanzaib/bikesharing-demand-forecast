from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from math import log, sqrt
from statistics import median
from typing import Sequence
from zoneinfo import ZoneInfo

from .models import Forecaster
from .series import Observation, validate_regular


@dataclass(frozen=True, slots=True)
class Fold:
    origin_index: int
    train_start: datetime
    train_end: datetime
    validation_start: datetime
    validation_end: datetime
    predictions: tuple[float, ...]
    actuals: tuple[float, ...]


def metrics(
    actuals: Sequence[float], predictions: Sequence[float], training: Sequence[float], *,
    mase_scale_override: float | None = None, rmsse_scale_override: float | None = None,
) -> dict[str, float | None]:
    if not actuals or len(actuals) != len(predictions):
        raise ValueError("actuals and predictions must have equal nonzero lengths")
    errors = [prediction - actual for actual, prediction in zip(actuals, predictions)]
    mae = sum(abs(error) for error in errors) / len(errors)
    rmse = sqrt(sum(error * error for error in errors) / len(errors))
    median_absolute_error = median(abs(error) for error in errors)
    mean_bias = sum(errors) / len(errors)
    denominator = sum(abs(actual) for actual in actuals)
    wape = sum(abs(error) for error in errors) / denominator if denominator else None
    differences = [training[i] - training[i - 1] for i in range(1, len(training))]
    mase_scale = mase_scale_override if mase_scale_override is not None else sum(abs(value) for value in differences) / max(len(differences), 1)
    rmsse_scale = rmsse_scale_override if rmsse_scale_override is not None else sum(value * value for value in differences) / max(len(differences), 1)
    mase = mae / mase_scale if mase_scale else None
    rmsse = rmse / sqrt(rmsse_scale) if rmsse_scale > 0 else None
    poisson_deviance = None
    if all(actual >= 0 and prediction >= 0 for actual, prediction in zip(actuals, predictions)):
        if not any(actual > 0 and prediction == 0 for actual, prediction in zip(actuals, predictions)):
            deviance_sum = 0.0
            for actual, prediction in zip(actuals, predictions):
                deviance_sum += 2 * prediction if actual == 0 else 2 * (actual * log(actual / prediction) - (actual - prediction))
            poisson_deviance = deviance_sum / len(actuals)
    return {"mae": mae, "rmse": rmse, "median_absolute_error": median_absolute_error,
            "wape": wape, "mase": mase, "rmsse": rmsse, "mean_bias": mean_bias,
            "poisson_deviance": poisson_deviance, "n": len(actuals)}


def rolling_origin(
    rows: list[Observation], model: Forecaster, *, horizon: int, folds: int, min_train_size: int
) -> tuple[list[Fold], dict[str, float | None]]:
    if horizon < 1 or folds < 1 or min_train_size < 2:
        raise ValueError("horizon and folds must be positive; min_train_size must be at least 2")
    interval = validate_regular(rows)
    first_origin = max(min_train_size, len(rows) - folds * horizon)
    origins = list(range(first_origin, len(rows), horizon))[:folds]
    if not origins:
        raise ValueError(f"need more observations: require at least {min_train_size + horizon}")
    result: list[Fold] = []
    pooled_actuals: list[float] = []
    pooled_predictions: list[float] = []
    weighted_scales: list[tuple[float, float, int]] = []
    for origin in origins:
        end = min(origin + horizon, len(rows))
        train = rows[:origin]
        actuals = [row.value for row in rows[origin:end]]
        predictions = model.predict([row.value for row in train], len(actuals))
        if train[0].target != "net_flow":
            predictions = [max(0.0, value) for value in predictions]
        result.append(Fold(origin, train[0].timestamp, train[-1].timestamp,
                           rows[origin].timestamp, rows[end - 1].timestamp,
                           tuple(predictions), tuple(actuals)))
        pooled_actuals.extend(actuals)
        pooled_predictions.extend(predictions)
        differences = [train[i].value - train[i - 1].value for i in range(1, len(train))]
        mean_absolute_scale = sum(abs(value) for value in differences) / len(differences)
        mean_squared_scale = sum(value * value for value in differences) / len(differences)
        weighted_scales.append((mean_absolute_scale, mean_squared_scale, len(actuals)))
    validation_points = sum(weight for _, _, weight in weighted_scales)
    mean_fold_scale = sum(scale * weight for scale, _, weight in weighted_scales) / validation_points
    mean_squared_fold_scale = sum(scale * weight for _, scale, weight in weighted_scales) / validation_points
    return result, metrics(pooled_actuals, pooled_predictions, (), mase_scale_override=mean_fold_scale,
                           rmsse_scale_override=mean_squared_fold_scale)


def make_forecast(rows: list[Observation], model: Forecaster, horizon: int) -> list[dict[str, object]]:
    interval = validate_regular(rows)
    predictions = model.predict([row.value for row in rows], horizon)
    if rows[0].target != "net_flow":
        predictions = [max(0.0, value) for value in predictions]
    origin = rows[-1].timestamp
    if rows[-1].temporal_resolution in {"1d", "1w"}:
        zone = ZoneInfo(rows[-1].timezone_name)
        step_days = 1 if rows[-1].temporal_resolution == "1d" else 7
        local_origin = origin.astimezone(zone)
        target_times = [(local_origin + timedelta(days=step_days * (i + 1))).astimezone(origin.tzinfo) for i in range(horizon)]
    else:
        target_times = [origin + timedelta(seconds=interval * (i + 1)) for i in range(horizon)]
    return [{"forecast_origin": origin.isoformat(), "target_timestamp": target_times[i].isoformat(),
             "horizon": i + 1, "point_prediction": value} for i, value in enumerate(predictions)]
