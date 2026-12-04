import numpy as np
import pandas as pd
import pytest

from alpha_research.features import (BIN_CENTRE, BIN_SCALE, MISSING_SENTINEL, feature_columns, onehot_indices,
                                     prep, prep_array, prep_quadratic, sentinel_to_nan)


def test_missing_sentinel_never_maps_into_bin_range():
    X = np.array([[MISSING_SENTINEL, 0, 9], [5, MISSING_SENTINEL, 2]], dtype=np.float32)
    Z = prep_array(X)
    p = X.shape[1]
    centred, ind = Z[:, :p], Z[:, p:]
    lowest, highest = (0 - BIN_CENTRE) / BIN_SCALE, (9 - BIN_CENTRE) / BIN_SCALE
    # missing -> exactly 0.0, strictly inside (lowest, highest), and flagged
    assert centred[0, 0] == 0.0 and centred[1, 1] == 0.0
    assert lowest < 0.0 < highest
    assert ind.tolist() == [[1, 0, 0], [0, 1, 0]]
    # present bins keep their order
    assert centred[0, 1] == pytest.approx(lowest) and centred[0, 2] == pytest.approx(highest)


def test_nan_and_sentinel_are_equivalent():
    X1 = np.array([[MISSING_SENTINEL, 3.0]], dtype=np.float32)
    X2 = np.array([[np.nan, 3.0]], dtype=np.float32)
    assert np.array_equal(prep_array(X1), prep_array(X2))
    assert np.isnan(sentinel_to_nan(X1)[0, 0])


def test_prep_dataframe_fixes_column_order_and_raises_on_missing():
    df = pd.DataFrame({"feature_b": [1.0, -1.0], "feature_a": [9.0, 0.0], "exped": ["e", "e"]})
    assert feature_columns(df) == ["feature_a", "feature_b"]
    Z = prep(df, ["feature_a", "feature_b"])
    assert Z.shape == (2, 4)
    assert Z[1, 1] == 0.0 and Z[1, 3] == 1.0
    with pytest.raises(KeyError):
        prep(df, ["feature_a", "feature_zzz"])


def test_quadratic_and_onehot_shapes():
    X = np.array([[MISSING_SENTINEL, 0, 9, 4]], dtype=np.float32)
    assert prep_quadratic(X).shape == (1, 12)
    idx = onehot_indices(X)
    assert idx.tolist() == [[0, 1, 10, 5]]
