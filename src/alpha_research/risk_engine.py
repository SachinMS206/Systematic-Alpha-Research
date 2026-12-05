"""Research risk tools. All losses are expressed as positive fractions of NAV."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.optimize import minimize


def _aligned(returns, weights):
    if not isinstance(returns,pd.DataFrame) or returns.empty or not returns.columns.is_unique or not returns.index.is_unique or not returns.index.is_monotonic_increasing:
        raise ValueError('ordered unique return panel required')
    if not isinstance(weights,pd.Series) or not weights.index.is_unique or set(weights.index)!=set(returns.columns):
        raise ValueError('weights must match assets')
    x=returns.astype(float); w=weights.reindex(x.columns).astype(float)
    if not np.isfinite(x.to_numpy()).all() or not np.isfinite(w).all() or (x<-1).any().any():
        raise ValueError('invalid returns/weights')
    return x,w


def tail_loss(pnl, confidence=.95):
    p=np.asarray(pnl,dtype=float)
    if p.ndim!=1 or len(p)<20 or not np.isfinite(p).all() or not 0<confidence<1: raise ValueError('invalid loss sample')
    losses=np.sort(-p); k=max(1,int(np.ceil(len(p)*(1-confidence)-1e-12)))
    return {'var':float(np.quantile(losses,confidence,method='higher')),'expected_shortfall':float(losses[-k:].mean()),'tail_count':k}


def risk_snapshot(returns, weights, confidence=.95, paths=20000, seed=17):
    x,w=_aligned(returns,weights)
    if len(x)<60 or paths<1000: raise ValueError('need 60 returns and 1000 paths')
    cov=x.cov().to_numpy(); ww=w.to_numpy(); variance=float(ww@cov@ww)
    if variance < -1e-12: raise ValueError('invalid covariance')
    # Zero-mean Gaussian shock assumption; no estimation of future expected returns.
    sim=np.random.default_rng(seed).normal(0,np.sqrt(max(variance,0)),paths)
    return {'confidence':confidence,'observations':len(x),'paths':paths,'seed':seed,
            'gross':float(w.abs().sum()),'net':float(w.sum()),'annualised_volatility':float(np.sqrt(max(variance,0)*252)),
            'historical':tail_loss(x@w,confidence),'gaussian_mc':tail_loss(sim,confidence),
            'worst_historical_day':float((x@w).min())}


def factor_loadings(returns, factors):
    if not returns.index.equals(factors.index) or len(returns)<60 or not factors.columns.is_unique: raise ValueError('aligned factor history required')
    x=factors.to_numpy(dtype=float); y=returns.to_numpy(dtype=float)
    if not np.isfinite(x).all() or not np.isfinite(y).all(): raise ValueError('missing factor observations')
    design=np.column_stack([np.ones(len(x)),x]); coef=np.linalg.lstsq(design,y,rcond=None)[0]
    if np.linalg.matrix_rank(design)<design.shape[1]: raise ValueError('collinear factors')
    return pd.DataFrame(coef[1:].T,index=returns.columns,columns=factors.columns)


def neutral_portfolio(signal, returns, loadings, gross_limit=1., asset_limit=.15, vol_target=.08, ridge=1e-5):
    """Maximise standardised score minus variance penalty, subject to exact net/factor neutrality.

    Exposure caps are target caps, not guaranteed intraday/drift limits. Cash is feasible.
    No optimizer fallback silently violates constraints.
    """
    x,s=_aligned(returns,signal)
    if len(x)<60 or set(loadings.index)!=set(x.columns) or not loadings.index.is_unique or not loadings.columns.is_unique: raise ValueError('invalid exposures')
    b=loadings.reindex(x.columns).to_numpy(dtype=float)
    if not np.isfinite(b).all() or not 0<gross_limit<=2 or not 0<asset_limit<=1 or not 0<vol_target<=1 or ridge<=0: raise ValueError('invalid limits')
    n=len(s); score=s.to_numpy(); score=(score-score.mean())/max(score.std(),1e-12)
    cov=x.cov().to_numpy()*252+np.eye(n)*ridge
    A=np.vstack([np.ones(n),b.T]); _,sing,v=np.linalg.svd(A,full_matrices=False); basis=v[sing>1e-10]
    # auxiliary long/short magnitude variables permit smooth gross constraint
    def obj(z):
        w=z[:n]; return float(5*w@cov@w-score@w+1e-7*z[n:].sum())
    cons=[{'type':'eq','fun':lambda z:basis@z[:n]},
          {'type':'ineq','fun':lambda z:gross_limit-z[n:].sum()},
          {'type':'ineq','fun':lambda z:z[n:]-z[:n]},
          {'type':'ineq','fun':lambda z:z[n:]+z[:n]}]
    result=minimize(obj,np.zeros(2*n),method='SLSQP',bounds=[(-asset_limit,asset_limit)]*n+[(0,asset_limit)]*n,constraints=cons,options={'ftol':1e-10,'maxiter':500})
    if not result.success: raise RuntimeError('optimisation failed: '+result.message)
    w=result.x[:n]; vol=np.sqrt(max(0,w@cov@w)); w*=min(1,vol_target/max(vol,1e-12))
    if np.max(np.abs(A@w))>1e-6 or np.abs(w).sum()>gross_limit+1e-6 or np.max(np.abs(w))>asset_limit+1e-6: raise RuntimeError('constraint violation')
    return pd.Series(w,index=x.columns,name='target_weight')


def stress_tests(returns, weights):
    """Fixed current weights applied to past shocks; not a historical strategy backtest."""
    x,w=_aligned(returns,weights); rows=[]
    for name,start,end in [('COVID sell-off','2020-02-19','2020-03-23'),('2022 rate shock','2022-01-03','2022-12-30')]:
        r=x.loc[start:end]
        if r.empty or r.index.min()>pd.Timestamp(start)+pd.Timedelta(days=4) or r.index.max()<pd.Timestamp(end)-pd.Timedelta(days=4): continue
        p=r@w
        if (p<=-1).any(): raise ValueError('stress portfolio exhausted')
        rows.append({'scenario':name,'days':len(r),'fixed_weight_compounded_return':float((1+p).prod()-1),'worst_day':float(p.min())})
    return pd.DataFrame(rows,columns=['scenario','days','fixed_weight_compounded_return','worst_day'])
