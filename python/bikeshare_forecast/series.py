from __future__ import annotations

import csv
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


@dataclass(frozen=True, slots=True)
class Observation:
    timestamp: datetime
    location_id: str
    target: str
    value: float
    temporal_resolution: str = "fixed"
    timezone_name: str = "UTC"


def parse_timestamp(raw: str) -> datetime:
    value = raw.strip()
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"invalid ISO timestamp {raw!r}") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"timestamp {raw!r} has no UTC offset; ambiguous local times are not accepted")
    return parsed.astimezone(timezone.utc)


def read_observations(path: str | Path) -> list[Observation]:
    observations: list[Observation] = []
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"timestamp", "location_id", "target", "value"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("demand CSV must have columns: timestamp,location_id,target,value")
        for line, row in enumerate(reader, start=2):
            try:
                value = float(row["value"])
                location = (row["location_id"] or "").strip()
                target = (row["target"] or "").strip()
                if not location or not target:
                    raise ValueError("location_id and target cannot be empty")
                if value != value or value in (float("inf"), float("-inf")):
                    raise ValueError("value must be finite")
                if target != "net_flow" and value < 0:
                    raise ValueError("count demand values must be nonnegative")
                observations.append(Observation(parse_timestamp(row["timestamp"]), location, target, value,
                                               row.get("temporal_resolution") or "fixed",
                                               row.get("timezone") or "UTC"))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line}: {exc}") from exc
    if not observations:
        raise ValueError(f"{path}: no observations found")
    return observations


def group_series(observations: Iterable[Observation]) -> dict[tuple[str, str], list[Observation]]:
    grouped: dict[tuple[str, str], list[Observation]] = {}
    for item in observations:
        grouped.setdefault((item.location_id, item.target), []).append(item)
    for key, rows in grouped.items():
        rows.sort(key=lambda row: row.timestamp)
        for previous, current in zip(rows, rows[1:]):
            if current.timestamp == previous.timestamp:
                raise ValueError(f"duplicate timestamp for location={key[0]!r}, target={key[1]!r}: {current.timestamp.isoformat()}")
            if current.timestamp < previous.timestamp:
                raise ValueError("timestamps must be strictly increasing")
    return grouped


def validate_regular(rows: list[Observation]) -> float:
    if len(rows) < 2:
        raise ValueError("each series needs at least two observations")
    seconds = (rows[1].timestamp - rows[0].timestamp).total_seconds()
    if seconds <= 0:
        raise ValueError("timestamps must be strictly increasing")
    resolution = rows[0].temporal_resolution
    timezone_name = rows[0].timezone_name
    if any(row.temporal_resolution != resolution or row.timezone_name != timezone_name for row in rows):
        raise ValueError("temporal resolution and timezone must be consistent within a series")
    if resolution not in {"fixed", "15m", "30m", "1h", "1d", "1w"}:
        raise ValueError(f"unsupported temporal resolution {resolution!r}")
    try:
        ZoneInfo(timezone_name)
    except ZoneInfoNotFoundError as exc:
        raise ValueError(f"unknown IANA timezone {timezone_name!r}") from exc
    expected_seconds = {"15m": 900, "30m": 1800, "1h": 3600}
    if resolution in expected_seconds and seconds != expected_seconds[resolution]:
        raise ValueError(f"timestamps do not match declared {resolution} resolution")
    if resolution in {"1d", "1w"}:
        try:
            zone = ZoneInfo(timezone_name)
        except ZoneInfoNotFoundError as exc:
            raise ValueError(f"unknown IANA timezone {timezone_name!r}") from exc
        calendar_days = 1 if resolution == "1d" else 7
        for previous, current in zip(rows, rows[1:]):
            local_previous = previous.timestamp.astimezone(zone)
            expected_local = local_previous + timedelta(days=calendar_days)
            expected_utc = expected_local.astimezone(timezone.utc)
            if current.timestamp != expected_utc:
                raise ValueError(f"irregular or missing local calendar interval after {previous.timestamp.isoformat()}; missing demand is not assumed to be zero")
        return seconds
    for previous, current in zip(rows, rows[1:]):
        if (current.timestamp - previous.timestamp).total_seconds() != seconds:
            raise ValueError(
                f"irregular or missing interval between {previous.timestamp.isoformat()} and {current.timestamp.isoformat()}; "
                "missing demand is not assumed to be zero"
            )
    return seconds


def aggregate_trips(
    source: str | Path,
    destination: str | Path,
    timestamp_column: str | None,
    location_column: str | None,
    resolution: str = "1h",
    timezone_name: str = "UTC",
    fill_missing: bool = False,
    overwrite: bool = False,
    *,
    target: str = "departures",
    end_timestamp_column: str | None = None,
    destination_column: str | None = None,
    location_id: str | None = None,
) -> dict[str, int | str]:
    units = {"15m": 900, "30m": 1800, "1h": 3600, "1d": 86400, "1w": 604800}
    if resolution not in units:
        raise ValueError(f"unsupported resolution {resolution!r}; choose one of {', '.join(units)}")
    if target not in {"departures", "arrivals", "total_activity", "net_flow"}:
        raise ValueError(f"unsupported target {target!r}")
    needs_departure = target in {"departures", "total_activity", "net_flow"}
    needs_arrival = target in {"arrivals", "total_activity", "net_flow"}
    if location_id is not None and not location_id.strip():
        raise ValueError("location_id override cannot be empty")
    if needs_departure and not timestamp_column:
        raise ValueError(f"target {target} requires a departure timestamp column")
    if needs_arrival and not end_timestamp_column:
        raise ValueError(f"target {target} requires --end-timestamp-column")
    if location_id is None and needs_departure and not location_column:
        raise ValueError("origin location column or location_id override is required")
    if location_id is None and needs_arrival and not destination_column:
        raise ValueError("destination location column or location_id override is required")
    try:
        local_zone = ZoneInfo(timezone_name)
    except ZoneInfoNotFoundError as exc:
        raise ValueError(f"unknown IANA timezone {timezone_name!r}") from exc
    counts: dict[tuple[datetime, str], int] = {}
    rows_read = 0
    with Path(source).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required_columns = set()
        if timestamp_column and needs_departure:
            required_columns.add(timestamp_column)
        if end_timestamp_column and needs_arrival:
            required_columns.add(end_timestamp_column)
        if location_id is None and location_column and needs_departure:
            required_columns.add(location_column)
        if location_id is None and destination_column and needs_arrival:
            required_columns.add(destination_column)
        if not reader.fieldnames or not required_columns.issubset(reader.fieldnames):
            raise ValueError(f"source columns not found; observed columns: {reader.fieldnames}")
        for line, row in enumerate(reader, start=2):
            try:
                events: list[tuple[datetime, str, int]] = []
                if needs_departure:
                    origin = location_id or (row[location_column] or "").strip()
                    if not origin:
                        raise ValueError("empty origin station")
                    events.append((parse_timestamp(row[timestamp_column]), origin, -1 if target == "net_flow" else 1))
                if needs_arrival:
                    destination_id = location_id or (row[destination_column] or "").strip()
                    if not destination_id:
                        raise ValueError("empty destination station")
                    events.append((parse_timestamp(row[end_timestamp_column]), destination_id, 1))
                for ts, location, delta in events:
                    local = ts.astimezone(local_zone)
                    if resolution == "15m":
                        bucket = local.replace(minute=(local.minute // 15) * 15, second=0, microsecond=0)
                    elif resolution == "30m":
                        bucket = local.replace(minute=(local.minute // 30) * 30, second=0, microsecond=0)
                    elif resolution == "1h":
                        bucket = local.replace(minute=0, second=0, microsecond=0)
                    elif resolution == "1d":
                        bucket = local.replace(hour=0, minute=0, second=0, microsecond=0)
                    else:
                        bucket = (local - timedelta(days=local.weekday())).replace(
                            hour=0, minute=0, second=0, microsecond=0
                        )
                    key = (bucket.astimezone(timezone.utc), location)
                    counts[key] = counts.get(key, 0) + delta
                rows_read += 1
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{source}:{line}: {exc}") from exc
    if not counts:
        raise ValueError("source contained no valid trips")

    locations = sorted({location for _, location in counts})
    ordered_times = sorted({ts for ts, _ in counts})
    if fill_missing:
        if resolution in {"15m", "30m", "1h"}:
            span = units[resolution]
            grid = []
            current = ordered_times[0]
            while current <= ordered_times[-1]:
                grid.append(current)
                current = datetime.fromtimestamp(int(current.timestamp()) + span, tz=timezone.utc)
            ordered_times = grid
        else:
            span_days = 1 if resolution == "1d" else 7
            start_local = ordered_times[0].astimezone(local_zone)
            end_local = ordered_times[-1].astimezone(local_zone)
            current_date = start_local.date()
            final_date = end_local.date()
            if resolution == "1w":
                current_date -= timedelta(days=current_date.weekday())
            grid = []
            while current_date <= final_date:
                local_bucket = datetime.combine(current_date, datetime.min.time(), tzinfo=local_zone)
                grid.append(local_bucket.astimezone(timezone.utc))
                current_date += timedelta(days=span_days)
            ordered_times = grid

    out = Path(destination)
    if Path(source).resolve() == out.resolve():
        raise ValueError("output must not overwrite the trip source")
    if out.exists() and not overwrite:
        raise ValueError(f"refusing to overwrite existing demand file {out}; pass --overwrite to replace it")
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", newline="", encoding="utf-8", dir=out.parent,
                                         prefix=f".{out.name}.", suffix=".part", delete=False) as handle:
            temporary_path = Path(handle.name)
            writer = csv.writer(handle)
            writer.writerow(["timestamp", "location_id", "target", "value", "temporal_resolution", "timezone"])
            for ts in ordered_times:
                for location in locations:
                    count = counts.get((ts, location))
                    if count is not None or fill_missing:
                        writer.writerow([ts.astimezone(local_zone).isoformat(), location, target, count or 0, resolution, timezone_name])
            handle.flush()
            os.fsync(handle.fileno())
        if overwrite:
            os.replace(temporary_path, out)
        else:
            os.link(temporary_path, out)
    except FileExistsError as exc:
        raise ValueError(f"refusing to overwrite existing demand file {out}; pass --overwrite to replace it") from exc
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return {"rows_read": rows_read, "aggregated_rows": sum(1 for (ts, loc) in counts), "locations": len(locations), "resolution": resolution, "timezone": timezone_name}
