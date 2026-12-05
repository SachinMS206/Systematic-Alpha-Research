import numpy as np
import pandas as pd
import pytest
from alpha_research.multi_asset_study import UNIVERSE
from alpha_research.risk_engine import tail_loss,risk_snapshot,factor_loadings,neutral_portfolio,stress_tests
from alpha_research.credit_macro import credit_panel,credit_research
from alpha_research.paper_forward import step,current_session

@pytest.fixture
def prices():
    rng=np.random.default_rng(17);idx=pd.bdate_range('2010-01-01','2025-12-31');return pd.DataFrame(100*np.exp(np.cumsum(rng.normal(0,.01,(len(idx),len(UNIVERSE))),axis=0)),index=idx,columns=UNIVERSE)

def test_tail_and_seed(prices):
    r=prices.pct_change().dropna().tail(252);w=pd.Series(0.,index=r.columns);w.iloc[:2]=[.5,-.5]
    d=tail_loss(np.arange(-99,1)/100,.95);assert d['expected_shortfall']>=d['var']
    a=risk_snapshot(r,w);assert a==risk_snapshot(r,w);assert a['historical']['expected_shortfall']>=a['historical']['var']
    assert risk_snapshot(r,w*0)['annualised_volatility']==0

def test_factor_neutral_caps(prices):
    r=prices.pct_change().dropna().tail(252);f=r[['SPY','TLT']];b=factor_loadings(r,f);w=neutral_portfolio(prices.pct_change(20).iloc[-1],r,b)
    assert abs(w.sum())<1e-6 and (b.T@w).abs().max()<1e-6
    assert w.abs().max()<=.150001 and w.abs().sum()<=1.000001
    assert risk_snapshot(r,w)['annualised_volatility']<=.080001
    assert len(stress_tests(prices.pct_change().dropna(),w))==2

def test_credit_no_future_leak(prices):
    a=credit_panel(prices);b=credit_panel(prices.iloc[:-10]);pd.testing.assert_frame_equal(a.loc[b.index],b)
    _,ic=credit_research(prices);assert len(ic)==8 and (ic.observations>900).all()

def test_paper_lag_and_duplicate():
    n=len(UNIVERSE);w=np.zeros(n);w[:2]=[.5,-.5];r=np.zeros(n);r[0]=.1
    s=step(None,'2027-01-04',r,w,True,'abc');assert s['nav']==1 and s['weights']==[0.]*n
    t=step(s,'2027-01-05',r,w,False,'abc');assert t['nav']<1 and t['row']['gross_return']==0 and t['row']['executed']
    u=step(t,'2027-01-06',r,w,False,'abc');assert u['row']['gross_return']==pytest.approx(.05) and not u['row']['executed']
    with pytest.raises(ValueError):step(u,'2027-01-06',r,w,False,'abc')
    with pytest.raises(ValueError):step(u,'2027-01-07',r,w,False,'different')

def test_exchange_clock():
    pytest.importorskip('exchange_calendars')
    assert current_session(pd.Timestamp('2027-01-04 19:00Z'))[0] is None
    assert current_session(pd.Timestamp('2027-01-04 22:00Z'))[0]==pd.Timestamp('2027-01-04')
    assert current_session(pd.Timestamp('2027-01-03 22:00Z'))[0] is None

def test_paper_calendar_and_frozen_model(tmp_path,prices,monkeypatch):
    pytest.importorskip('exchange_calendars')
    import exchange_calendars as xc
    from alpha_research.paper_forward import freeze,advance,export_reports,load_frozen
    monkeypatch.setattr('alpha_research.paper_forward.utc_now',lambda:pd.Timestamp('2026-12-05 12:00Z'))
    cal=xc.get_calendar('XNYS',start='2010-01-01',end='2027-12-31')
    dates=cal.sessions_in_range('2010-01-04','2027-01-07').tz_localize(None)
    rng=np.random.default_rng(123);px=pd.DataFrame(100*np.exp(np.cumsum(rng.normal(0,.01,(len(dates),len(UNIVERSE))),axis=0)),index=dates,columns=UNIVERSE)
    root=tmp_path/'frozen';commit='a'*40
    freeze(px.loc[:'2017-12-31'],root,commit,'SYNTHETIC TEST ONLY')
    with pytest.raises(FileExistsError):freeze(px,root,commit,'SYNTHETIC')
    # Simulated clock only in test; the CLI never exposes this argument.
    for date in ['2027-01-04','2027-01-05']:
        s=advance(px.loc[:date].tail(160),root,commit,'SYNTHETIC TEST ONLY',now=pd.Timestamp(date+' 22:00Z'))
    assert s['row']['executed'];assert export_reports(root,tmp_path/'out')['sessions']==2
    with pytest.raises(ValueError,match='missed'):advance(px.loc[:'2027-01-07'].tail(160),root,commit,'SYNTHETIC',now=pd.Timestamp('2027-01-07 22:00Z'))
    with pytest.raises(ValueError,match='code commit'):advance(px.loc[:'2027-01-06'].tail(160),root,'b'*40,'SYNTHETIC',now=pd.Timestamp('2027-01-06 22:00Z'))
    (root/'training.csv').write_text('tampered')
    with pytest.raises(ValueError,match='changed'):load_frozen(root)
