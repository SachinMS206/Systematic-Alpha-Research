import numpy as np
import pandas as pd
from alpha_research.multi_asset_study import ledger, weights, metrics

def test_next_close_execution_and_cost():
    px=pd.DataFrame({'a':[100.,110.,121.,133.1],'b':[100.,100.,100.,100.]})
    w=pd.DataFrame({'a':[1.]*4,'b':[0.]*4})
    l=ledger(px,w,cost_bps=0,slippage_bps=0,borrow_bps=0)
    assert np.allclose(l.net_return,[0,0,.1,.1])
    assert np.isclose(l.nav.iloc[-1],1.21)
    c=ledger(px,w,cost_bps=10,slippage_bps=5,borrow_bps=0)
    assert c.nav.iloc[-1]<l.nav.iloc[-1]
    assert metrics(c)['max_drawdown']<0

def test_dollar_neutral_and_borrow():
    s=pd.DataFrame([[1.,2.,3.],[3.,2.,1.],[1.,2.,3.]])
    w=weights(s);assert np.allclose(w.sum(axis=1),0);assert np.allclose(w.abs().sum(axis=1),1)
    px=pd.DataFrame(100.,index=s.index,columns=s.columns)
    c=ledger(px,w,cost_bps=0,slippage_bps=0,borrow_bps=100)
    assert c.net_return.iloc[-1]<0

def test_ties_and_no_free_initial_exposure():
    s=pd.DataFrame([[1.,1.,1.],[1.,2.,3.]])
    assert weights(s).iloc[0].abs().sum()==0
