import numpy as np
import pandas as pd
import pytest
from alpha_research.market_backtest import momentum_backtest, risk_summary


def prices():
    return pd.DataFrame({'a': [100, 110, 121, 133.1, 146.41],
                         'b': [100, 100, 100, 100, 100]},
                        index=pd.date_range('2020-01-01', periods=5))


def test_signal_delay_and_cost():
    result = momentum_backtest(prices(), lookback=1, cost_bps=10)
    assert result.iloc[:2].gross_exposure.eq(0).all()
    assert result.iloc[2].gross_return == 0
    assert result.iloc[2].turnover == pytest.approx(1)
    assert result.iloc[2].net_return == pytest.approx(-0.001)
    assert result.iloc[3].gross_return == pytest.approx(0.05)
    assert result.iloc[3].turnover > 0  # drift-adjusted rebalance
    assert risk_summary(result)['max_drawdown'] <= -0.0009


def test_future_prices_do_not_change_past_ledger():
    px = prices(); full = momentum_backtest(px, lookback=1)
    changed = px.copy(); changed.iloc[-1, 0] *= 2
    pd.testing.assert_frame_equal(full.iloc[:-1], momentum_backtest(changed, lookback=1).iloc[:-1])


def test_missing_and_unordered_data_rejected():
    px = prices(); px.iloc[2, 0] = np.nan
    with pytest.raises(ValueError): momentum_backtest(px, lookback=1)
    with pytest.raises(ValueError): momentum_backtest(prices().iloc[::-1], lookback=1)
