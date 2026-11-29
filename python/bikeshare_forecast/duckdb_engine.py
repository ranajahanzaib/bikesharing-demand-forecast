"""DuckDB analytical querying engine over Parquet datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import duckdb


class AnalyticalQueryEngine:
    """Analytical query engine backed by DuckDB querying Parquet files directly."""

    def __init__(self, parquet_path: Optional[str | Path] = None):
        self.conn = duckdb.connect(database=":memory:")
        if parquet_path:
            self.register_parquet("departures", parquet_path)

    def register_parquet(self, view_name: str, path: str | Path) -> None:
        p = Path(path).resolve()
        if not p.exists():
            raise FileNotFoundError(f"Parquet file not found: {p}")
        self.conn.execute(f"CREATE OR REPLACE VIEW {view_name} AS SELECT * FROM read_parquet('{p.as_posix()}')")

    def execute_query(self, sql: str) -> List[Dict[str, Any]]:
        """Execute a SQL query and return rows as list of dicts."""
        cursor = self.conn.execute(sql)
        columns = [desc[0] for desc in cursor.description]
        results = []
        for row in cursor.fetchall():
            d = {}
            for col, val in zip(columns, row):
                # Ensure JSON-serializable types
                if hasattr(val, "isoformat"):
                    d[col] = val.isoformat()
                else:
                    d[col] = val
            results.append(d)
        return results

    def station_aggregates(self, start_time: Optional[str] = None, end_time: Optional[str] = None) -> List[Dict[str, Any]]:
        """Compute station-level demand volume and descriptive statistics."""
        where_clauses = []
        if start_time:
            where_clauses.append(f"timestamp >= '{start_time}'")
        if end_time:
            where_clauses.append(f"timestamp <= '{end_time}'")
        where = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

        sql = f"""
        SELECT 
            location_id,
            COUNT(*) as interval_count,
            SUM(value) as total_departures,
            ROUND(AVG(value), 2) as mean_departures,
            ROUND(STDDEV(value), 2) as std_departures,
            MIN(value) as min_departures,
            MAX(value) as max_departures
        FROM departures
        {where}
        GROUP BY location_id
        ORDER BY total_departures DESC
        """
        return self.execute_query(sql)

    def temporal_profile(self, location_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Compute hour-of-week demand profile using DuckDB date extraction."""
        where = f"WHERE location_id = '{location_id}'" if location_id else ""
        sql = f"""
        SELECT 
            EXTRACT(DOW FROM TRY_CAST(timestamp AS TIMESTAMPTZ)) as day_of_week,
            EXTRACT(HOUR FROM TRY_CAST(timestamp AS TIMESTAMPTZ)) as hour_of_day,
            COUNT(*) as observation_count,
            ROUND(AVG(value), 2) as average_demand,
            ROUND(STDDEV(value), 2) as demand_variance
        FROM departures
        {where}
        GROUP BY day_of_week, hour_of_day
        ORDER BY day_of_week, hour_of_day
        """
        return self.execute_query(sql)
