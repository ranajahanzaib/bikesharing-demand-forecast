-- Bikesharing Demand Forecast: PostgreSQL Metadata Schema Migration
-- Matches PLAN.md Section 27: PostgreSQL Metadata Schema

CREATE TABLE IF NOT EXISTS datasets (
    id VARCHAR(64) PRIMARY KEY,
    name VARCHAR(255) NOT NULL,
    description TEXT,
    source_url TEXT,
    license VARCHAR(128),
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS dataset_versions (
    id VARCHAR(64) PRIMARY KEY,
    dataset_id VARCHAR(64) NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
    version VARCHAR(32) NOT NULL,
    storage_uri TEXT NOT NULL,
    sha256_checksum VARCHAR(64) NOT NULL,
    row_count BIGINT,
    size_bytes BIGINT,
    temporal_coverage_start TIMESTAMPTZ,
    temporal_coverage_end TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (dataset_id, version)
);

CREATE TABLE IF NOT EXISTS ingestion_runs (
    id VARCHAR(64) PRIMARY KEY,
    dataset_id VARCHAR(64) NOT NULL REFERENCES datasets(id),
    status VARCHAR(32) NOT NULL DEFAULT 'pending',
    bytes_downloaded BIGINT NOT NULL DEFAULT 0,
    source_checksum VARCHAR(64),
    error_message TEXT,
    started_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    completed_at TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS preparation_runs (
    id VARCHAR(64) PRIMARY KEY,
    dataset_version_id VARCHAR(64) NOT NULL REFERENCES dataset_versions(id),
    status VARCHAR(32) NOT NULL DEFAULT 'pending',
    records_processed BIGINT NOT NULL DEFAULT 0,
    records_valid BIGINT NOT NULL DEFAULT 0,
    records_invalid BIGINT NOT NULL DEFAULT 0,
    output_parquet_uri TEXT,
    quality_report_uri TEXT,
    started_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    completed_at TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS districts (
    id VARCHAR(64) PRIMARY KEY,
    name VARCHAR(255) NOT NULL,
    borough VARCHAR(255),
    polygon_geojson JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS stations (
    id VARCHAR(64) PRIMARY KEY,
    external_id VARCHAR(64) NOT NULL,
    name VARCHAR(255) NOT NULL,
    latitude DOUBLE PRECISION NOT NULL,
    longitude DOUBLE PRECISION NOT NULL,
    capacity INTEGER NOT NULL DEFAULT 0,
    district_id VARCHAR(64) REFERENCES districts(id),
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS station_versions (
    id VARCHAR(64) PRIMARY KEY,
    station_id VARCHAR(64) NOT NULL REFERENCES stations(id) ON DELETE CASCADE,
    capacity INTEGER NOT NULL,
    district_id VARCHAR(64) REFERENCES districts(id),
    effective_from TIMESTAMPTZ NOT NULL,
    effective_to TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS feature_definitions (
    id VARCHAR(64) PRIMARY KEY,
    feature_name VARCHAR(128) NOT NULL,
    feature_type VARCHAR(64) NOT NULL,
    description TEXT,
    dependencies JSONB NOT NULL DEFAULT '[]'::jsonb,
    transform_logic TEXT,
    missing_value_policy VARCHAR(64) NOT NULL DEFAULT 'reject',
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS feature_sets (
    id VARCHAR(64) PRIMARY KEY,
    version VARCHAR(64) NOT NULL,
    schema_hash VARCHAR(64) NOT NULL,
    feature_list JSONB NOT NULL DEFAULT '[]'::jsonb,
    storage_uri TEXT NOT NULL,
    row_count BIGINT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS experiments (
    id VARCHAR(64) PRIMARY KEY,
    name VARCHAR(128) NOT NULL UNIQUE,
    description TEXT,
    target VARCHAR(64) NOT NULL DEFAULT 'departures',
    spatial_resolution VARCHAR(32) NOT NULL DEFAULT 'station',
    temporal_resolution VARCHAR(32) NOT NULL DEFAULT 'hourly',
    mlflow_experiment_id VARCHAR(64),
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS experiment_runs (
    id VARCHAR(64) PRIMARY KEY,
    experiment_id VARCHAR(64) NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
    run_name VARCHAR(128) NOT NULL,
    model_family VARCHAR(64) NOT NULL,
    hyperparameters JSONB NOT NULL DEFAULT '{}'::jsonb,
    metrics JSONB NOT NULL DEFAULT '{}'::jsonb,
    mlflow_run_id VARCHAR(64),
    git_commit VARCHAR(40),
    status VARCHAR(32) NOT NULL DEFAULT 'pending',
    started_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    completed_at TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS models (
    id VARCHAR(64) PRIMARY KEY,
    name VARCHAR(128) NOT NULL UNIQUE,
    model_family VARCHAR(64) NOT NULL,
    description TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS model_versions (
    id VARCHAR(64) PRIMARY KEY,
    model_id VARCHAR(64) NOT NULL REFERENCES models(id) ON DELETE CASCADE,
    version VARCHAR(32) NOT NULL,
    lifecycle_state VARCHAR(32) NOT NULL DEFAULT 'Candidate',
    artifact_uri TEXT NOT NULL,
    artifact_checksum VARCHAR(64) NOT NULL,
    parameters JSONB NOT NULL DEFAULT '{}'::jsonb,
    evaluation_summary JSONB NOT NULL DEFAULT '{}'::jsonb,
    runtime_compatibility VARCHAR(64) NOT NULL DEFAULT 'rust_portable',
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (model_id, version)
);

CREATE TABLE IF NOT EXISTS model_promotions (
    id VARCHAR(64) PRIMARY KEY,
    model_version_id VARCHAR(64) NOT NULL REFERENCES model_versions(id) ON DELETE CASCADE,
    from_state VARCHAR(32) NOT NULL,
    to_state VARCHAR(32) NOT NULL,
    promoted_by VARCHAR(128) NOT NULL DEFAULT 'system',
    reason TEXT,
    promoted_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS backtest_folds (
    id VARCHAR(64) PRIMARY KEY,
    experiment_run_id VARCHAR(64) REFERENCES experiment_runs(id) ON DELETE CASCADE,
    fold_index INTEGER NOT NULL,
    forecast_origin TIMESTAMPTZ NOT NULL,
    train_start TIMESTAMPTZ NOT NULL,
    train_end TIMESTAMPTZ NOT NULL,
    val_start TIMESTAMPTZ NOT NULL,
    val_end TIMESTAMPTZ NOT NULL,
    mae DOUBLE PRECISION,
    rmse DOUBLE PRECISION,
    wape DOUBLE PRECISION,
    coverage_90 DOUBLE PRECISION,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS evaluation_metrics (
    id VARCHAR(64) PRIMARY KEY,
    model_version_id VARCHAR(64) NOT NULL REFERENCES model_versions(id) ON DELETE CASCADE,
    target VARCHAR(64) NOT NULL,
    spatial_resolution VARCHAR(32) NOT NULL,
    temporal_resolution VARCHAR(32) NOT NULL,
    horizon_hours INTEGER NOT NULL,
    mae DOUBLE PRECISION NOT NULL,
    rmse DOUBLE PRECISION NOT NULL,
    wape DOUBLE PRECISION NOT NULL,
    mase DOUBLE PRECISION,
    baseline_skill DOUBLE PRECISION,
    empirical_coverage_90 DOUBLE PRECISION,
    calculated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS forecast_runs (
    id VARCHAR(64) PRIMARY KEY,
    model_version_id VARCHAR(64) NOT NULL REFERENCES model_versions(id),
    target VARCHAR(64) NOT NULL DEFAULT 'departures',
    spatial_resolution VARCHAR(32) NOT NULL,
    temporal_resolution VARCHAR(32) NOT NULL,
    forecast_origin TIMESTAMPTZ NOT NULL,
    horizon_hours INTEGER NOT NULL,
    weather_mode VARCHAR(32) NOT NULL DEFAULT 'independent',
    status VARCHAR(32) NOT NULL DEFAULT 'completed',
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS forecast_artifacts (
    id VARCHAR(64) PRIMARY KEY,
    forecast_run_id VARCHAR(64) NOT NULL REFERENCES forecast_runs(id) ON DELETE CASCADE,
    storage_uri TEXT NOT NULL,
    sha256_checksum VARCHAR(64) NOT NULL,
    point_count BIGINT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS monitoring_runs (
    id VARCHAR(64) PRIMARY KEY,
    model_version_id VARCHAR(64) NOT NULL REFERENCES model_versions(id),
    window_start TIMESTAMPTZ NOT NULL,
    window_end TIMESTAMPTZ NOT NULL,
    rolling_mae DOUBLE PRECISION,
    rolling_wape DOUBLE PRECISION,
    coverage_90 DOUBLE PRECISION,
    status VARCHAR(32) NOT NULL DEFAULT 'healthy',
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS drift_events (
    id VARCHAR(64) PRIMARY KEY,
    monitoring_run_id VARCHAR(64) REFERENCES monitoring_runs(id),
    model_version_id VARCHAR(64) NOT NULL REFERENCES model_versions(id),
    feature_name VARCHAR(128) NOT NULL,
    psi_score DOUBLE PRECISION,
    ks_statistic DOUBLE PRECISION,
    severity VARCHAR(32) NOT NULL DEFAULT 'warning',
    detected_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    resolved_at TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS jobs (
    id VARCHAR(64) PRIMARY KEY,
    job_type VARCHAR(64) NOT NULL,
    status VARCHAR(32) NOT NULL DEFAULT 'pending',
    parameters JSONB NOT NULL DEFAULT '{}'::jsonb,
    attempt_count INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL DEFAULT 3,
    error_message TEXT,
    started_at TIMESTAMPTZ,
    completed_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS job_events (
    id BIGSERIAL PRIMARY KEY,
    job_id VARCHAR(64) NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    event_type VARCHAR(64) NOT NULL,
    payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS audit_logs (
    id BIGSERIAL PRIMARY KEY,
    actor VARCHAR(128) NOT NULL,
    action VARCHAR(128) NOT NULL,
    entity_type VARCHAR(64) NOT NULL,
    entity_id VARCHAR(64) NOT NULL,
    details JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- Indices for performance
CREATE INDEX IF NOT EXISTS idx_stations_district ON stations(district_id);
CREATE INDEX IF NOT EXISTS idx_evaluation_metrics_model ON evaluation_metrics(model_version_id);
CREATE INDEX IF NOT EXISTS idx_forecast_runs_model ON forecast_runs(model_version_id);
CREATE INDEX IF NOT EXISTS idx_drift_events_model ON drift_events(model_version_id);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);
