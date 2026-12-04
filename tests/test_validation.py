import numpy as np
import pandas as pd
import pytest

from alpha_research.validation import PurgedWalkForward, block_robustness, paired_t, shuffle_within_era_null


def test_folds_chronological_and_embargoed():
    eno = pd.Series(np.repeat(np.arange(5000, 5400), 3))
    wf = PurgedWalkForward([5200, 5270, 5340], 5400, embargo=50)
    prev_end = -1
    for f, tri, tei in wf.split(eno):
        tr, te = eno.iloc[tri], eno.iloc[tei]
        assert len(tr) and len(te)
        # no train era within `embargo` of any test era, and all train eras before all test eras
        assert tr.max() < te.min() - 50 + 1  # tr.max() <= test_start - embargo - 1
        assert te.min() - tr.max() > 50
        assert te.min() > prev_end  # test windows advance monotonically and do not overlap
        prev_end = te.max()
    folds = wf.folds()
    assert [f.test_start for f in folds] == [5200, 5270, 5340]
    assert folds[-1].test_end == 5400 and folds[0].test_end == 5270


def test_training_rows_never_leak_from_the_future():
    eno = pd.Series(np.arange(100))
    wf = PurgedWalkForward([60, 80], 100, embargo=10)
    for f, tri, tei in wf.split(eno):
        assert set(eno.iloc[tri]) & set(eno.iloc[tei]) == set()
        assert eno.iloc[tri].max() < f.test_start - 10


def test_from_fractions_covers_tail():
    eno = pd.Series(np.repeat(np.arange(1000, 1300), 2))
    wf = PurgedWalkForward.from_fractions(eno, n_folds=3, test_frac=0.45, embargo=50)
    assert wf.folds()[-1].test_end == 1300
    assert wf.folds()[0].train_end == wf.folds()[0].test_start - 50


def test_invalid_specs_raise():
    with pytest.raises(ValueError):
        PurgedWalkForward([10, 5], 20)
    with pytest.raises(ValueError):
        PurgedWalkForward([10], 5)


def test_paired_t_and_blocks():
    idx = pd.Index([f"e{i:03d}" for i in range(70)])
    a = pd.Series(np.arange(70, dtype=float), index=idx)
    m, t, n = paired_t(a + 1.0, a)  # exactly constant difference -> zero sd -> infinite t
    assert m == 1.0 and n == 70 and t == float("inf")
    m, t, n = paired_t(a, a)
    assert t == 0.0
    rng = np.random.default_rng(0)
    d = pd.Series(rng.standard_normal(70) + 0.5, index=idx)
    m, t, n = paired_t(d, pd.Series(0.0, index=idx))
    assert t == pytest.approx(d.mean() / (d.std(ddof=1) / np.sqrt(70)))
    b = block_robustness(d, n_blocks=7)
    assert len(b) == 7 and b["n_eras"].sum() == 70
    assert 0 <= b.attrs["frac_positive"] <= 1


def test_shuffle_within_era_keeps_era_distribution():
    by = pd.Series(np.repeat([0, 1], 50))
    v = pd.Series(np.arange(100, dtype=float))
    s = shuffle_within_era_null(v, by, np.random.default_rng(0))
    assert sorted(s[by == 0]) == sorted(v[by == 0]) and sorted(s[by == 1]) == sorted(v[by == 1])
    assert not s.equals(v)
