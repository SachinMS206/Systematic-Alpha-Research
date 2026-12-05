import numpy as np
import pandas as pd
from alpha_research.relative_value_followup import scheduled_ledger,relative_features

def test_weekly_executes_next_session_and_holds():
    dates=pd.bdate_range("2025-01-06",periods=10)
    px=pd.DataFrame({"a":100*1.01**np.arange(10),"b":100*.99**np.arange(10)},index=dates)
    target=pd.DataFrame({"a":.5,"b":-.5},index=dates)
    l=scheduled_ledger(px,target,"weekly",0,0,0,0)
    assert l.turnover.iloc[0]==0 and l.turnover.iloc[1]>0
    assert (l.turnover.iloc[2:6]==0).all()
    assert l.turnover.iloc[6]>0
    assert l.net_return.iloc[1]==0 and l.net_return.iloc[2]>0
    assert l.gross_exposure.iloc[2]!=1

def test_relative_features_demeaned():
    rng=np.random.default_rng(3)
    px=pd.DataFrame(100*np.exp(np.cumsum(rng.normal(0,.01,(140,3)),axis=0)),index=pd.bdate_range("2020-01-01",periods=140))
    f=relative_features(px)
    assert np.allclose(f.groupby(level=0).mean(),0,atol=1e-12)
