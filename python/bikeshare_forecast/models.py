from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Protocol, Sequence


class Forecaster(Protocol):
    name: str

    def predict(self, history: Sequence[float], horizon: int) -> list[float]: ...


@dataclass(frozen=True, slots=True)
class LastValue:
    name: str = "last_value"

    def predict(self, history: Sequence[float], horizon: int) -> list[float]:
        _check(history, horizon)
        return [history[-1]] * horizon


@dataclass(frozen=True, slots=True)
class HistoricalMean:
    name: str = "historical_mean"

    def predict(self, history: Sequence[float], horizon: int) -> list[float]:
        _check(history, horizon)
        mean = sum(history) / len(history)
        return [mean] * horizon


@dataclass(frozen=True, slots=True)
class SeasonalNaive:
    season_length: int
    name: str = "seasonal_naive"

    def predict(self, history: Sequence[float], horizon: int) -> list[float]:
        _check(history, horizon)
        if self.season_length < 1 or len(history) < self.season_length:
            raise ValueError("season length must be positive and no longer than the training history")
        return [history[-self.season_length + (i % self.season_length)] for i in range(horizon)]


@dataclass(frozen=True, slots=True)
class HistoricalSeasonalMean:
    season_length: int
    name: str = "historical_seasonal_mean"

    def predict(self, history: Sequence[float], horizon: int) -> list[float]:
        _check(history, horizon)
        if self.season_length < 1 or len(history) < self.season_length:
            raise ValueError("season length must be positive and no longer than the training history")
        totals = [0.0] * self.season_length
        counts = [0] * self.season_length
        for index, value in enumerate(history):
            slot = index % self.season_length
            totals[slot] += value
            counts[slot] += 1
        seasonal_means = [total / count for total, count in zip(totals, counts, strict=True)]
        return [seasonal_means[(len(history) + offset) % self.season_length] for offset in range(horizon)]


@dataclass(frozen=True, slots=True)
class MovingAverage:
    window: int
    name: str = "moving_average"

    def predict(self, history: Sequence[float], horizon: int) -> list[float]:
        _check(history, horizon)
        if self.window < 1 or len(history) < self.window:
            raise ValueError("window must be positive and no longer than the training history")
        mean = sum(history[-self.window :]) / self.window
        return [mean] * horizon


@dataclass(frozen=True, slots=True)
class ExponentialSmoothing:
    alpha: float
    name: str = "exponential_smoothing"

    def predict(self, history: Sequence[float], horizon: int) -> list[float]:
        _check(history, horizon)
        _check_smoothing(self.alpha)
        level = history[0]
        for value in history[1:]:
            level = self.alpha * value + (1 - self.alpha) * level
        return [level] * horizon


@dataclass(frozen=True, slots=True)
class HoltLinear:
    alpha: float
    beta: float
    name: str = "holt_linear"

    def predict(self, history: Sequence[float], horizon: int) -> list[float]:
        _check(history, horizon)
        _check_smoothing(self.alpha)
        _check_smoothing(self.beta)
        if len(history) < 2:
            raise ValueError("Holt linear trend needs at least two training observations")
        level = history[0]
        trend = history[1] - history[0]
        for value in history[1:]:
            previous_level = level
            level = self.alpha * value + (1 - self.alpha) * (level + trend)
            trend = self.beta * (level - previous_level) + (1 - self.beta) * trend
        return [level + step * trend for step in range(1, horizon + 1)]


@dataclass(frozen=True, slots=True)
class HoltWintersAdditive:
    season_length: int
    alpha: float
    beta: float
    gamma: float
    name: str = "holt_winters_additive"

    def predict(self, history: Sequence[float], horizon: int) -> list[float]:
        _check(history, horizon)
        _check_smoothing(self.alpha)
        _check_smoothing(self.beta)
        _check_smoothing(self.gamma)
        season = self.season_length
        if season < 2 or len(history) < season * 2:
            raise ValueError("additive Holt-Winters needs at least two complete seasons")
        first_mean = sum(history[:season]) / season
        second_mean = sum(history[season : 2 * season]) / season
        level = first_mean
        trend = (second_mean - first_mean) / season
        seasonal = [history[index] - first_mean for index in range(season)]
        for index, value in enumerate(history):
            seasonal_index = index % season
            previous_level = level
            level = self.alpha * (value - seasonal[seasonal_index]) + (1 - self.alpha) * (level + trend)
            trend = self.beta * (level - previous_level) + (1 - self.beta) * trend
            seasonal[seasonal_index] = self.gamma * (value - level) + (1 - self.gamma) * seasonal[seasonal_index]
        return [level + step * trend + seasonal[(len(history) + step - 1) % season]
                for step in range(1, horizon + 1)]


@dataclass(frozen=True, slots=True)
class SARIMAForecaster:
    """Per-series SARIMA model fitted from scratch for every forecast origin."""

    order: tuple[int, int, int] = (1, 0, 0)
    seasonal_order: tuple[int, int, int, int] = (1, 0, 0, 24)
    maxiter: int = 100
    name: str = "sarima"

    def predict(self, history: Sequence[float], horizon: int) -> list[float]:
        _check(history, horizon)
        _check_sarima_configuration(self.order, self.seasonal_order, self.maxiter)
        p, d, q = self.order
        seasonal_p, seasonal_d, seasonal_q, period = self.seasonal_order
        minimum_history = max(10, p + d + q + 2,
                              2 * period if period > 1 and (seasonal_p or seasonal_d or seasonal_q) else 0)
        if len(history) < minimum_history:
            raise ValueError(f"SARIMA needs at least {minimum_history} training observations for this configuration")
        try:
            from statsmodels.tsa.statespace.sarimax import SARIMAX
        except ImportError as exc:
            raise ValueError("SARIMA requires the project statsmodels dependency; run `make setup`") from exc
        try:
            fitted = SARIMAX(history, order=self.order, seasonal_order=self.seasonal_order,
                             enforce_stationarity=True, enforce_invertibility=True).fit(
                                 disp=False, maxiter=self.maxiter)
            predictions = [float(value) for value in fitted.forecast(steps=horizon)]
        except Exception as exc:
            raise ValueError(f"SARIMA fitting or forecasting failed for order={self.order}, "
                             f"seasonal_order={self.seasonal_order}: {exc}") from exc
        if len(predictions) != horizon or any(not math.isfinite(value) for value in predictions):
            raise ValueError("SARIMA returned non-finite or incorrectly sized forecasts")
        return predictions


def _check(history: Sequence[float], horizon: int) -> None:
    if not history:
        raise ValueError("training history cannot be empty")
    if horizon < 1:
        raise ValueError("horizon must be positive")
    if any(not value == value or value in (float("inf"), float("-inf")) for value in history):
        raise ValueError("history values must be finite")


def create_model(
    name: str, *, season_length: int = 24, window: int = 24,
    alpha: float = 0.3, beta: float = 0.1, gamma: float = 0.1,
    sarima_order: tuple[int, int, int] = (1, 0, 0),
    sarima_seasonal_order: tuple[int, int, int, int] = (1, 0, 0, 24),
    sarima_maxiter: int = 100,
) -> Forecaster:
    models: dict[str, Forecaster] = {
        "last_value": LastValue(),
        "historical_mean": HistoricalMean(),
        "historical_seasonal_mean": HistoricalSeasonalMean(season_length),
        "seasonal_naive": SeasonalNaive(season_length),
        "moving_average": MovingAverage(window),
        "exponential_smoothing": ExponentialSmoothing(alpha),
        "holt_linear": HoltLinear(alpha, beta),
        "holt_winters_additive": HoltWintersAdditive(season_length, alpha, beta, gamma),
        "sarima": SARIMAForecaster(sarima_order, sarima_seasonal_order, sarima_maxiter),
    }
    try:
        return models[name]
    except KeyError as exc:
        raise ValueError(f"unknown model {name!r}; choose from {', '.join(models)}") from exc


def _check_smoothing(value: float) -> None:
    if not 0 <= value <= 1:
        raise ValueError("smoothing parameters must be between 0 and 1")


def _check_sarima_configuration(order: tuple[int, int, int], seasonal_order: tuple[int, int, int, int], maxiter: int) -> None:
    if len(order) != 3 or len(seasonal_order) != 4:
        raise ValueError("SARIMA order must be p,d,q and seasonal order must be P,D,Q,s")
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 0
           for value in (*order, *seasonal_order)):
        raise ValueError("SARIMA orders must be nonnegative integers")
    if sum((*order, *seasonal_order[:3])) > 8:
        raise ValueError("SARIMA total AR, differencing, and MA orders are limited to 8")
    if any(seasonal_order[:3]) and seasonal_order[3] < 2:
        raise ValueError("seasonal SARIMA terms require a period s of at least 2")
    if isinstance(maxiter, bool) or not isinstance(maxiter, int) or not 1 <= maxiter <= 500:
        raise ValueError("SARIMA maxiter must be between 1 and 500")
