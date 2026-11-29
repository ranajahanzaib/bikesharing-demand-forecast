import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bikeshare_forecast.experiments import MLflowTracker


class MLflowTrackerTests(unittest.TestCase):
    def test_log_artifact_to_local_tracking(self):
        artifact_path = Path("data/results/backtest-seasonal-naive.json")
        if not artifact_path.exists():
            self.skipTest("Backtest artifact not found")

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "mlflow.db"
            tracker = MLflowTracker(tracking_uri=f"sqlite:///{db_path.as_posix()}")
            run_id = tracker.log_evaluation_artifact(
                artifact_path,
                experiment_name="unit-test-experiment",
                run_name="test-seasonal-naive",
            )
            self.assertIsNotNone(run_id)
            self.assertTrue(len(run_id) > 0)


if __name__ == "__main__":
    unittest.main()
