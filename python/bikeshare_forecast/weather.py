"""Normalize ECCC historical hourly CSV exports without treating LST as DST-aware time."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path


FIELDS = {
    "temperature_c": ("Temp (°C)", "Temp Flag"),
    "relative_humidity_pct": ("Rel Hum (%)", "Rel Hum Flag"),
    "precipitation_mm": ("Precip. Amount (mm)", "Precip. Amount Flag"),
    "wind_direction_10deg": ("Wind Dir (10s deg)", "Wind Dir Flag"),
    "wind_speed_kmh": ("Wind Spd (km/h)", "Wind Spd Flag"),
    "visibility_km": ("Visibility (km)", "Visibility Flag"),
    "station_pressure_kpa": ("Stn Press (kPa)", "Stn Press Flag"),
    "dew_point_c": ("Dew Point Temp (°C)", "Dew Point Temp Flag"),
    "humidex": ("Hmdx", "Hmdx Flag"),
    "wind_chill_c": ("Wind Chill", "Wind Chill Flag"),
}
OUTPUT_FIELDS = ["station_id", "climate_id", "station_name", "latitude", "longitude",
                 "source_time_basis", "source_datetime_local", "utc_offset", "timestamp_utc",
                 *FIELDS.keys(), *(f"{name}_flag" for name in FIELDS), "weather"]
NUMBER = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _publish(staged: Path, destination: Path, overwrite: bool) -> None:
    if overwrite:
        os.replace(staged, destination)
        return
    try:
        os.link(staged, destination)
    except FileExistsError as exc:
        raise ValueError(f"refusing to overwrite existing output {destination}") from exc
    staged.unlink()


def _offset(value: str) -> timezone:
    match = re.fullmatch(r"([+-])(\d{2}):(\d{2})", value)
    if not match:
        raise ValueError("UTC offset must use explicit ±HH:MM form for the source period")
    hours, minutes = int(match[2]), int(match[3])
    if hours > 14 or minutes > 59 or (hours == 14 and minutes != 0):
        raise ValueError("UTC offset is outside the supported range")
    delta = timedelta(hours=hours, minutes=minutes) * (1 if match[1] == "+" else -1)
    return timezone(delta)


def normalize_eccc_hourly(source_path: str, output_path: str, report_path: str,
                          station_id: str, utc_offset: str, overwrite: bool = False) -> dict[str, object]:
    """Write canonical observation rows. ECCC LST is fixed standard time; caller supplies its offset."""
    source, output, report = Path(source_path), Path(output_path), Path(report_path)
    if not station_id.strip():
        raise ValueError("station ID is required")
    tz = _offset(utc_offset)
    if output.resolve() == report.resolve():
        raise ValueError("weather CSV and quality report must use different paths")
    for path in (output, report):
        if path.exists() and not overwrite:
            raise ValueError(f"refusing to overwrite existing output {path}; pass --overwrite to replace it")
    output.parent.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    counters: dict[str, int] = {"rows_read": 0, "rows_written": 0, "rows_rejected": 0}
    missing = {name: 0 for name in FIELDS}
    climates: set[str] = set()
    metadata: tuple[str, str, str] | None = None
    temporary: Path | None = None
    try:
        with source.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            required = {"Date/Time (LST)", "Climate ID", "Station Name", "Latitude (y)", "Longitude (x)",
                        *(column for pair in FIELDS.values() for column in pair)}
            if not reader.fieldnames or not required.issubset(reader.fieldnames):
                absent = sorted(required - set(reader.fieldnames or []))
                raise ValueError(f"ECCC CSV is missing required columns: {', '.join(absent)}")
            fd, temp_name = tempfile.mkstemp(prefix=f".{output.name}.", suffix=".part", dir=output.parent)
            temporary = Path(temp_name)
            with os.fdopen(fd, "w", newline="", encoding="utf-8") as destination:
                writer = csv.DictWriter(destination, fieldnames=OUTPUT_FIELDS)
                writer.writeheader()
                seen: set[tuple[str, str]] = set()
                for row in reader:
                    counters["rows_read"] += 1
                    try:
                        local = datetime.strptime(row["Date/Time (LST)"].strip(), "%Y-%m-%d %H:%M")
                        climate = row["Climate ID"].strip()
                        station = row["Station Name"].strip()
                        latitude = float(row["Latitude (y)"])
                        longitude = float(row["Longitude (x)"])
                        if not climate or not station or not (-90 <= latitude <= 90) or not (-180 <= longitude <= 180):
                            raise ValueError("invalid station metadata")
                        point = {"station_id": station_id, "climate_id": climate, "station_name": station,
                                 "latitude": f"{latitude:.6f}", "longitude": f"{longitude:.6f}",
                                 "source_time_basis": "ECCC_LST_FIXED_STANDARD_TIME",
                                 "source_datetime_local": local.isoformat(timespec="minutes"),
                                 "utc_offset": utc_offset,
                                 "timestamp_utc": local.replace(tzinfo=tz).astimezone(timezone.utc).isoformat(timespec="minutes")}
                        row_missing: list[str] = []
                        for name, (column, flag_column) in FIELDS.items():
                            raw = (row.get(column) or "").strip()
                            if not raw or raw.upper() in {"NA", "N/A", "M", "///"}:
                                point[name] = ""
                                row_missing.append(name)
                            elif NUMBER.fullmatch(raw):
                                point[name] = format(float(raw), ".12g")
                            else:
                                raise ValueError(f"invalid numeric value in {column}")
                            point[f"{name}_flag"] = (row.get(flag_column) or "").strip()
                        point["weather"] = (row.get("Weather") or "").strip()
                        key = (climate, point["timestamp_utc"])
                        if key in seen:
                            raise ValueError("duplicate station timestamp")
                        current_metadata = (station, point["latitude"], point["longitude"])
                        if metadata is not None and metadata != current_metadata:
                            raise ValueError("station metadata changes within one input file")
                        seen.add(key)
                        metadata = current_metadata
                        climates.add(climate)
                        writer.writerow(point)
                        counters["rows_written"] += 1
                        for name in row_missing:
                            missing[name] += 1
                    except (ValueError, TypeError, KeyError):
                        counters["rows_rejected"] += 1
                destination.flush()
                os.fsync(destination.fileno())
        if not counters["rows_written"]:
            raise ValueError("ECCC CSV contains no valid hourly observations")
        if len(climates) != 1:
            raise ValueError("expected exactly one ECCC Climate ID in the input")
        if output.exists() and not overwrite:
            raise ValueError(f"refusing to overwrite existing output {output}")
        _publish(temporary, output, overwrite)
        temporary = None
        result: dict[str, object] = {
            "schema_version": "1.0.0", "artifact_type": "weather_observations", "source": "Environment and Climate Change Canada",
            "attribution": "Environment and Climate Change Canada historical climate data; attribution requested",
            "source_time_basis": "ECCC_LST_FIXED_STANDARD_TIME", "utc_offset": utc_offset,
            "station_id": station_id, "climate_id": next(iter(climates)), "input_sha256": _sha256(source),
            "output_sha256": _sha256(output), "output": str(output), **counters,
            "missing_values_by_field": missing,
            "limitations": ["ECCC historical observations are not historical weather forecasts.",
                            "Rows rejected for invalid metadata, timestamps, numeric values, or duplicate timestamps are counted, not imputed."]}
        fd, report_tmp_name = tempfile.mkstemp(prefix=f".{report.name}.", suffix=".part", dir=report.parent)
        report_tmp = Path(report_tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as report_handle:
                report_handle.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
                report_handle.flush()
                os.fsync(report_handle.fileno())
            _publish(report_tmp, report, overwrite)
        finally:
            report_tmp.unlink(missing_ok=True)
        return result
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
