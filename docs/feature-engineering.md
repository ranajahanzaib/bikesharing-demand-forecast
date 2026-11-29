# Feature engineering

The declarative registry lives in [`configs/features/default.json`](../configs/features/default.json). Each feature records its ID, computation kind, data type, dependencies, availability assumption, missing-value policy, supported temporal resolutions, required history, and implementation version. The engine computes the registry schema hash and writes it with every feature-frame artifact.

Implemented features include local calendar components and cyclical encodings, optional holiday membership, demand lags, rolling mean/median/population standard deviation/minimum/maximum, an exponentially weighted mean, a recent trend, and explicitly supplied station latitude/longitude/capacity. Feature-frame generation uses Python + Polars expressions for lag, rolling, EWM, and trend transforms; timezone-aware calendar features remain computed with Python's IANA timezone support.

`python3 -m bikeshare_forecast features observations.csv features.json` creates one-step supervised rows. For a row targeting time `t`, feature history is strictly `observations[:t]`; the target observation at `t` and all later observations are excluded. Lag and rolling values that lack the requested history are `null` under the registered policy. The feature artifact records the source data hash, feature-set ID, and feature-schema hash.

## Limits

- Calendar, holiday, lag, rolling, EWM, trend, and station feature definitions are implemented in both Python and Rust from the same versioned JSON registry. Shared feature schema hashes and a golden parity fixture are checked in both language suites.
- The Rust feature engine is a library foundation; production inference does not yet call it, and training/serving parity has only been demonstrated for the shared golden fixture, not the full forecast pipeline.
- Historical numeric transforms are computed with vectorized Polars expressions per series. Calendar values are still produced per row through Python timezone rules; larger multi-series inputs and streaming execution have not yet been benchmarked.
- Holiday dates and station metadata must be supplied by callers. Their provenance/version is not yet stored in the artifact.
- Weather features and metadata fitted from training periods are not implemented.
- Feature output feeds global Ridge, LightGBM, XGBoost, and CPU CatBoost training commands. A unified training interface remains open.

To inspect or customize feature definitions, pass `--config path/to/feature-set.json` to the `features` command. Feature IDs should remain stable when only the description changes; change implementation/schema version when calculation behavior changes.
