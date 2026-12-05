"""Descriptive risk attribution and serial-dependence-aware historical uncertainty."""
from __future__ import annotations
import numpy as np
import pandas as pd


def block_intervals(returns, block=20, paths=2000, seed=17):
    """Circular moving-block bootstrap, jointly sampled dates across strategies.

    Conditional on observed history and fixed specifications, not a forecast;
    intervals are marginal, not adjusted for multiple strategy comparisons.
    """
    a=np.asarray(returns,dtype=float)
    if a.ndim!=2 or not np.isfinite(a).all() or len(a)<2*block or block<1 or paths<2:
        raise ValueError('need complete aligned returns and adequate block history')
    rng=np.random.default_rng(seed); n=len(a); chunks=(n+block-1)//block
    starts=rng.integers(0,n,size=(paths,chunks))
    idx=((starts[:,:,None]+np.arange(block))%n).reshape(paths,-1)[:,:n]
    sampled=a[idx]; means=sampled.mean(axis=1); std=sampled.std(axis=1,ddof=1)
    sharpe=np.divide(means*np.sqrt(252),std,out=np.full_like(means,np.nan),where=std>0)
    annual=252*means
    rows=[]
    for i,name in enumerate(returns.columns):
        lo,hi=np.quantile(annual[:,i],[.025,.975]); sl,sh=np.nanquantile(sharpe[:,i],[.025,.975]) if np.isfinite(sharpe[:,i]).any() else (np.nan,np.nan)
        rows.append(dict(strategy=name,block_days=block,paths=paths,annual_mean_lower=lo,annual_mean_upper=hi,sharpe_lower=sl,sharpe_upper=sh))
    return pd.DataFrame(rows)


def factor_attribution(returns, prices, lag=5):
    """Contemporaneous ETF-return proxy exposures, with Newey-West HAC errors.

    Not a prediction or causal model, and intercept is not established alpha.
    """
    r=prices.pct_change(fill_method=None)
    f=pd.DataFrame({'equity_SPY':r.SPY,'duration_TLT_minus_SHY':r.TLT-r.SHY,'credit_HYG_minus_LQD':r.HYG-r.LQD,'gold_GLD':r.GLD})
    data=returns.join(f,how='inner').dropna(); n=len(data)
    X=np.column_stack((np.ones(n),data[f.columns].to_numpy())); k=X.shape[1]
    if n<=k+lag or np.linalg.matrix_rank(X)<k: raise ValueError('insufficient independent factor observations')
    inv=np.linalg.inv(X.T@X); rows=[]
    for name in returns:
        y=data[name].to_numpy(); b=np.linalg.lstsq(X,y,rcond=None)[0]; e=y-X@b; z=X*e[:,None]
        meat=z.T@z
        for j in range(1,lag+1):
            cross=z[j:].T@z[:-j]; meat+=(1-j/(lag+1))*(cross+cross.T)
        cov=inv@meat@inv*n/(n-k); se=np.sqrt(np.maximum(np.diag(cov),0))
        denom=np.sum((y-y.mean())**2); r2=1-e@e/denom if denom>0 else np.nan
        for term,coef,error in zip(['daily_intercept',*f.columns],b,se):
            rows.append(dict(strategy=name,term=term,coefficient=coef,hac_se=error,ci_lower=coef-1.96*error,ci_upper=coef+1.96*error,r_squared=r2,days=n,hac_lag=lag))
    return pd.DataFrame(rows)
