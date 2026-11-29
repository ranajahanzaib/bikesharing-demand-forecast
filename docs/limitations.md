# Limitations

This is an initial forecasting-engine slice, not the complete platform described in the specification.

- Nine statistical baseline forecasters, regularized linear models, and bounded LightGBM, XGBoost, and CPU CatBoost workflows with timestamp-safe holdout and rolling-origin refits are implemented. Rust batch inference supports their portable numeric tree artifacts. CatBoost count forecasts use RMSE with a zero clamp because CatBoost Poisson loss requires GPU. SARIMAX with exogenous regressors, categorical tree inference, and automated tuning are not implemented.
- Rust/Polars preparation writes a validated Parquet copy and quality report, but currently materializes rows in memory. Python + Polars compute demand lag, rolling, EWM, and trend features; the portable Ridge and Rust batch runtime remain one-step. Python feature and forecast commands still consume canonical CSV, and Parquet output is not partitioned.
- No prediction intervals are produced or calibrated.
- The Go API is a loopback-only local artifact server. It has no authentication, remote deployment support, database, orchestration, integrated Rust inference endpoint, object storage, MLflow registry, or production monitoring.
- Trip aggregation requires the operator to map actual source columns. Historical BIXI schemas and station identifiers may vary.
- Trip counts are observed fulfilled demand and can be constrained by station supply. They are not inventory, latent demand, or unmet-demand estimates.
- Zero filling is valid only when the downloaded source and interval coverage establish that an absent row means no recorded trips. Seasonal closures and missing source periods must be handled explicitly.
- Backtest metrics are not model rankings. Comparisons require matching data versions, forecast origins, target definitions, horizons, and evaluation cohorts.
- No real BIXI data was downloaded or benchmarked as part of this implementation, so there are no empirical performance results.
- Station relocation, opening/closing histories, geography, and district boundaries are not modeled.
- Hourly intraday aggregation follows elapsed UTC hours. A local fall-back wall-clock hour is represented twice with distinct UTC offsets; consumers should retain these offsets when labeling plots.
