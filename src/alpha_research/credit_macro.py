"""ETF proxy credit research: not cash bond pricing or directly observed spreads."""
from __future__ import annotations
import numpy as np
import pandas as pd

ASSETS=('HYG','LQD','IEF','SHY','SPY','TLT','GLD')

def credit_panel(prices,window=60):
    if window<20 or not set(ASSETS)<=set(prices.columns) or not prices.index.is_unique or not prices.index.is_monotonic_increasing: raise ValueError('invalid panel')
    p=prices.loc[:,list(ASSETS)].astype(float)
    if not np.isfinite(p.to_numpy()).all() or (p<=0).any().any(): raise ValueError('complete positive prices required')
    r=p.pct_change(fill_method=None); rates=r.IEF-r.SHY
    out=pd.DataFrame(index=p.index)
    for ticker in ('HYG','LQD'):
        # Lagged empirical hedge ratio: no current return in estimation.
        beta=(r[ticker].rolling(window).cov(rates)/rates.rolling(window).var().replace(0,np.nan)).shift(1)
        out[ticker+'_rates_beta']=beta
        out[ticker+'_rates_hedged_return']=r[ticker]-beta*rates
    out['credit_relative_return']=out.HYG_rates_hedged_return-out.LQD_rates_hedged_return
    out['equity_excess']=r.SPY-r.SHY
    out['duration_proxy']=r.TLT-r.SHY
    out['equity_vol20']=r.SPY.rolling(20).std()*np.sqrt(252)
    out['credit_momentum20']=out.credit_relative_return.rolling(20).sum()
    out['gold_return']=r.GLD
    return out


def credit_research(prices):
    """Descriptive predictive associations, split before/after 2022; no strategy selection."""
    p=credit_panel(prices); future=sum(p.credit_relative_return.shift(-i) for i in range(2,7)); rows=[]
    names=['credit_momentum20','equity_vol20','equity_excess','duration_proxy']
    for label,start,end in [('2018–2021','2018-01-01','2022-01-01'),('2022–2025 exploratory','2022-01-01','2026-01-01')]:
        idx=p.index[(p.index>=start)&(p.index<end)]
        if len(idx)<7: continue
        # Drop the final six observations so labels cannot cross split boundary.
        z=p.loc[idx[:-6],names].assign(future_5session_relative=future).dropna()
        for name in names:
            rows.append({'period':label,'feature':name,'observations':len(z),'spearman_ic':float(z[name].corr(z.future_5session_relative,method='spearman')) if len(z)>2 else np.nan})
    return p,pd.DataFrame(rows)
