from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.data_loader import _read_cached, _write_cache


class CloudCompatibilityTests(unittest.TestCase):
    def test_cache_uses_csv_without_pyarrow(self) -> None:
        frame = pd.DataFrame(
            {
                "Open": [100.0],
                "High": [101.0],
                "Low": [99.0],
                "Close": [100.5],
                "Volume": [1000],
            },
            index=pd.to_datetime(["2026-01-01"]),
        )
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch("src.data_loader._parquet_available", return_value=False):
                _write_cache(frame, frame, "TEST.NS", root)
                restored = _read_cached("TEST.NS", root)
            self.assertTrue((root / "processed" / "TEST_NS.csv").exists())
            self.assertFalse((root / "processed" / "TEST_NS.parquet").exists())
            pd.testing.assert_index_equal(
                restored.index.normalize().rename(None),
                frame.index.normalize().rename(None),
            )
            self.assertEqual(restored["Close"].iloc[0], 100.5)


if __name__ == "__main__":
    unittest.main()
