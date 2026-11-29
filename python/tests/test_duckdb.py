import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bikeshare_forecast.duckdb_engine import AnalyticalQueryEngine


class DuckDBEngineTests(unittest.TestCase):
    def setUp(self):
        self.parquet_path = Path("data/normalized/departures.parquet")
        if not self.parquet_path.exists():
            self.skipTest("Parquet dataset not present")

    def test_query_aggregates(self):
        engine = AnalyticalQueryEngine(self.parquet_path)
        aggregates = engine.station_aggregates()
        self.assertGreater(len(aggregates), 0)
        first = aggregates[0]
        self.assertIn("location_id", first)
        self.assertIn("total_departures", first)
        self.assertGreater(first["total_departures"], 0)

    def test_temporal_profile(self):
        engine = AnalyticalQueryEngine(self.parquet_path)
        profile = engine.temporal_profile()
        self.assertGreater(len(profile), 0)
        first = profile[0]
        self.assertIn("day_of_week", first)
        self.assertIn("hour_of_day", first)
        self.assertIn("average_demand", first)


if __name__ == "__main__":
    unittest.main()
