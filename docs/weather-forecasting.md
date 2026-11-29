# Weather data and forecasting

## Current data path

The Go ingestion command downloads one immutable month of ECCC hourly observations and writes a checksum manifest. The Python `normalize-weather` command converts that raw CSV into versioned canonical observations and a quality/provenance report. Supply the fixed UTC offset for ECCC local standard time explicitly; Montréal's `-05:00` standard offset remains `-05:00` in summer source timestamps. Do not reinterpret these values with an IANA daylight-saving timezone.

Canonical observations preserve timestamp provenance, station and Climate IDs, coordinates, source quality flags, blank measurements, and descriptive weather text. Invalid rows and duplicate station timestamps are counted and excluded. No values are filled or interpolated.

## Forecasting constraints

Canonical observations are measured weather, not archived forecasts. The current forecasting features and models do not join or consume weather data. A future evaluation may use observations only in an explicitly labeled oracle experiment or as historical inputs available before the forecast origin. Operational weather-aware evaluation requires weather forecasts archived with their issue time and valid time. Scenario forecasts require an explicitly supplied future weather scenario. The application must keep these modes separate and must never report oracle results as operational performance.

## Current limitations

- Station selection and period-specific offset verification are operator responsibilities.
- Weather and demand are not joined; no weather features or nonlinear response transformations are implemented.
- Historical forecast archives, weather-aware model comparisons, weather laboratory views, and scenario forecasting are not implemented.
- Rejected-row detail is currently aggregate counts; source-specific row diagnostics and station catalog validation remain future work.
