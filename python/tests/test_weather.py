from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bikeshare_forecast.weather import normalize_eccc_hourly


HEADERS = ["Longitude (x)", "Latitude (y)", "Station Name", "Climate ID", "Date/Time (LST)",
           "Temp (°C)", "Temp Flag", "Dew Point Temp (°C)", "Dew Point Temp Flag", "Rel Hum (%)", "Rel Hum Flag",
           "Precip. Amount (mm)", "Precip. Amount Flag", "Wind Dir (10s deg)", "Wind Dir Flag", "Wind Spd (km/h)",
           "Wind Spd Flag", "Visibility (km)", "Visibility Flag", "Stn Press (kPa)", "Stn Press Flag", "Hmdx",
           "Hmdx Flag", "Wind Chill", "Wind Chill Flag", "Weather"]


def row(timestamp: str, temperature: str = "-4.2") -> dict[str, str]:
    values = {header: "" for header in HEADERS}
    values.update({"Longitude (x)": "-73.75", "Latitude (y)": "45.47", "Station Name": "MONTREAL TEST",
                   "Climate ID": "7025250", "Date/Time (LST)": timestamp, "Temp (°C)": temperature,
                   "Temp Flag": "", "Rel Hum (%)": "80", "Rel Hum Flag": "", "Weather": "Snow"})
    return values


class WeatherNormalizationTests(unittest.TestCase):
    def test_normalizes_fixed_standard_time_and_preserves_missing_values(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source, output, report = base / "raw.csv", base / "weather.csv", base / "quality.json"
            with source.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=HEADERS)
                writer.writeheader()
                writer.writerow(row("2024-07-01 12:00"))
                writer.writerow(row("2024-07-01 13:00", ""))
            result = normalize_eccc_hourly(str(source), str(output), str(report), "5415", "-05:00")
            with output.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(rows[0]["timestamp_utc"], "2024-07-01T17:00+00:00")
            self.assertEqual(rows[0]["source_time_basis"], "ECCC_LST_FIXED_STANDARD_TIME")
            self.assertEqual(rows[1]["temperature_c"], "")
            self.assertEqual(result["rows_written"], 2)
            self.assertEqual(result["missing_values_by_field"]["temperature_c"], 1)
            self.assertEqual(json.loads(report.read_text())["climate_id"], "7025250")

    def test_counts_invalid_rows_and_refuses_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source, output, report = base / "raw.csv", base / "weather.csv", base / "quality.json"
            with source.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=HEADERS)
                writer.writeheader()
                writer.writerow(row("2024-01-01 00:00"))
                writer.writerow(row("not-a-time"))
            result = normalize_eccc_hourly(str(source), str(output), str(report), "5415", "-05:00")
            self.assertEqual(result["rows_rejected"], 1)
            with self.assertRaisesRegex(ValueError, "refusing to overwrite"):
                normalize_eccc_hourly(str(source), str(output), str(report), "5415", "-05:00")

    def test_requires_explicit_fixed_offset(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "raw.csv"
            source.write_text("", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "explicit ±HH:MM"):
                normalize_eccc_hourly(str(source), str(base / "out.csv"), str(base / "report.json"), "5415", "America/Montreal")


if __name__ == "__main__":
    unittest.main()
