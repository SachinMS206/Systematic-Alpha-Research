import numpy as np
import pandas as pd
from alpha_research.market_diagnostics import block_intervals, factor_attribution


def test_joint_bootstrap_is_reproducible_and_identical_series_match():
    r=np.random.default_rng(12).normal(.001,.01,120)
    df=pd.DataFrame({'a':r,'b':r})
    a=block_intervals(df,paths=100); b=block_intervals(df,paths=100)
    pd.testing.assert_frame_equal(a,b)
    assert np.allclose(a.iloc[0,1:].astype(float),a.iloc[1,1:].astype(float))
    assert (a.annual_mean_upper>=a.annual_mean_lower).all()


def test_factor_attribution_recovers_known_beta():
    rng=np.random.default_rng(8); idx=pd.bdate_range('2022-01-01',periods=300)
    px=pd.DataFrame(np.exp(np.cumsum(rng.normal(0,.01,(300,6)),axis=0)),index=idx,columns=['SPY','TLT','SHY','HYG','LQD','GLD'])
    r=px.pct_change(); ret=pd.DataFrame({'strategy':.0001+0.3*r.SPY+0.4*(r.HYG-r.LQD)})
    result=factor_attribution(ret,px).set_index('term')
    assert np.isclose(result.loc['equity_SPY','coefficient'],.3)
    assert np.isclose(result.loc['credit_HYG_minus_LQD','coefficient'],.4)
    assert np.isclose(result.loc['daily_intercept','coefficient'],.0001)
