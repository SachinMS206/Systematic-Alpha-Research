"""Generate descriptive research and illustrative risk snapshots; no realised P&L claim."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from alpha_research.multi_asset_study import UNIVERSE,weights
from alpha_research.credit_macro import credit_research
from alpha_research.risk_engine import risk_snapshot,factor_loadings,neutral_portfolio,stress_tests

def main():
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True);g.add_argument('--download',action='store_true');g.add_argument('--prices',type=Path);g.add_argument('--synthetic',action='store_true');p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.synthetic:
        dates=pd.bdate_range('2010-01-01','2025-12-31');rng=np.random.default_rng(17);px=pd.DataFrame(100*np.exp(np.cumsum(rng.normal(0,.01,(len(dates),len(UNIVERSE))),axis=0)),index=dates,columns=UNIVERSE);source='SYNTHETIC'
    elif a.download:
        import yfinance as yf
        px=yf.download(list(UNIVERSE),start='2010-01-01',end='2026-01-01',auto_adjust=True,progress=False,threads=False)['Close'].reindex(columns=UNIVERSE);source='Yahoo Finance adjusted closes via yfinance'
    else: px=pd.read_csv(a.prices,index_col='date',parse_dates=True).reindex(columns=UNIVERSE);source='User-supplied adjusted closes'
    px.index=pd.to_datetime(px.index).tz_localize(None);px=px.loc['2010':'2025'];
    if any((px.index.year==y).sum()<240 for y in range(2010,2026)) or not np.isfinite(px.to_numpy()).all() or (px<=0).any().any(): raise ValueError('incomplete prices')
    panel,ic=credit_research(px); r=px.pct_change(fill_method=None).dropna(); history=r.tail(252)
    factors=pd.DataFrame({'equity':history.SPY-history.SHY,'credit':history.HYG-history.LQD,'duration':history.TLT-history.SHY,'gold':history.GLD},index=history.index)
    beta=factor_loadings(history,factors);s=px.pct_change(20,fill_method=None).iloc[-1];raw=weights(pd.DataFrame([s],columns=UNIVERSE)).iloc[0];neutral=neutral_portfolio(s,history,beta)
    a.out.mkdir(parents=True,exist_ok=True);ic.to_csv(a.out/'credit_predictive_associations.csv',index=False)
    pd.DataFrame({'unconstrained':raw,'factor_neutral':neutral}).to_csv(a.out/'illustrative_weights.csv',index_label='asset'); pd.DataFrame({'unconstrained':beta.T@raw,'factor_neutral':beta.T@neutral}).to_csv(a.out/'factor_exposures.csv',index_label='factor')
    for label,w in [('unconstrained',raw),('factor_neutral',neutral)]: stress_tests(r,w).to_csv(a.out/f'{label}_stress.csv',index=False)
    result={'source':source,'status':'EXPLORATORY fixed-date risk illustration; not strategy returns','as_of':str(px.index[-1].date()),'input_sha256':hashlib.sha256(px.to_csv().encode()).hexdigest(),'unconstrained':risk_snapshot(history,raw),'factor_neutral':risk_snapshot(history,neutral)}
    (a.out/'risk_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False));print(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__': main()
