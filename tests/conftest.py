import os
import sys

import pytest

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from alpha_research.synthetic import make_synthetic  # noqa: E402


@pytest.fixture(scope="session")
def small_df():
    """Small SYNTHETIC frame shared by the tests (60 eras x 90 rows x 40 features)."""
    return make_synthetic(n_eras=60, rows_per_era=90, n_features=40, n_signal=6, seed=1, target_nan_rate=0.02)
