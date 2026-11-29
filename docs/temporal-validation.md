# Temporal validation

Backtests use an expanding window: every fold trains on observations strictly before its forecast origin and evaluates the next configured horizon. Origins are separated by the horizon, with the final validation fold allowed to be shorter when the series ends. There is no random split, and future rows are never passed to model prediction.

For seasonal-naive models, choose a season length no greater than the training history in every fold. Hourly weekly seasonality is 168 observations; 15-minute weekly seasonality is 672. The evaluator fails with an actionable error if a model cannot use the first fold's history.

MAE and RMSE use the pooled evaluation rows. WAPE is total absolute error divided by total observed demand and is null when total observed demand is zero. MASE scales pooled MAE by the validation-point-weighted mean of each fold's in-sample mean absolute one-step difference; it is null when that scale is zero. Small evaluation cohorts can yield unstable estimates; the JSON includes sample count and fold boundaries for inspection.

Median absolute error and mean forecast bias (prediction minus observation) are also reported. RMSSE uses the validation-point-weighted mean squared one-step training difference as its scale and is null for constant training histories. Poisson deviance is calculated for nonnegative targets when every positive observation has a positive prediction; it is `null` when a log term is undefined. Signed net-flow results do not receive Poisson deviance.
