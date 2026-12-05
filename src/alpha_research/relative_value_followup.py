"""Exploratory follow-up to inspected historical results. No independent alpha claim."""
import numpy as np
import pandas as pd
from .multi_asset_study import UNIVERSE, weights, metrics, VALIDATION_START
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from lightgbm import LGBMRegressor

def relative_features(px):
    r=px.pct_change(fill_method=None)
    frames={f"mom{n}":px.pct_change(n,fill_method=None) for n in (5,20,60,120)}
    frames.update({f"vol{n}":r.rolling(n).std() for n in (20,60)})
    return pd.concat({k:v.sub(v.mean(axis=1),axis=0).stack() for k,v in frames.items()},axis=1).dropna()

def relative_signals(px):
    f=relative_features(px)
    y=px.shift(-6)/px.shift(-1)-1
    y=y.sub(y.mean(axis=1),axis=0).stack().rename("y")
    joined=f.join(y).dropna()
    dates=px.index[px.index<pd.Timestamp(VALIDATION_START)]
    if len(dates)<252: raise ValueError("insufficient training history")
    train=joined.loc[joined.index.get_level_values(0)<=dates[-7]]
    models={"relative_ridge":make_pipeline(StandardScaler(),Ridge(alpha=100)),
            "relative_lightgbm":LGBMRegressor(n_estimators=100,num_leaves=7,max_depth=3,learning_rate=.03,min_child_samples=100,random_state=17,n_jobs=2,verbosity=-1)}
    result={"reversal":-px.pct_change(5,fill_method=None)}
    for k,m in models.items():
        m.fit(train[f.columns],train.y)
        result[k]=pd.Series(m.predict(f),index=f.index).unstack().reindex_like(px)
    return result

def scheduled_ledger(px,target,frequency="weekly",cost_bps=5.,slippage_bps=2.,borrow_bps=100.,financing_bps=300.):
    """Execute one session after decision. No rebalancing on other sessions."""
    if frequency not in ("daily","weekly"): raise ValueError("invalid frequency")
    if not px.index.equals(target.index) or not px.columns.equals(target.columns): raise ValueError("unaligned")
    if not np.isfinite(px.to_numpy()).all() or (px<=0).any().any() or not np.isfinite(target.to_numpy()).all(): raise ValueError("invalid inputs")
    if min(cost_bps,slippage_bps,borrow_bps,financing_bps)<0: raise ValueError("negative frictions")
    if (target.abs().sum(axis=1)>1+1e-9).any(): raise ValueError("target gross exceeds one")
    weeks=px.index.to_period("W-SUN")
    decision=np.r_[True,weeks[1:]!=weeks[:-1]] if frequency=="weekly" else np.ones(len(px),dtype=bool)
    execute=np.r_[False,decision[:-1]]
    desired=target.shift(1).fillna(0).to_numpy()
    prev=np.zeros(px.shape[1]); nav=1.; rows=[]
    for r,w,trade in zip(px.pct_change(fill_method=None).fillna(0).to_numpy(),desired,execute):
        gross=float(prev@r)
        carry=(np.maximum(-prev,0).sum()*borrow_bps+max(prev.sum()-1,0)*financing_bps)/252/1e4
        pre=1+gross-carry
        if pre<=0: raise ValueError("insolvency")
        drift=prev*(1+r)/pre
        q=1.; turn=0.
        if trade:
            rate=(cost_bps+slippage_bps)/1e4
            for _ in range(30):
                new=1-rate*np.abs(q*w-drift).sum()
                if abs(new-q)<1e-12: q=new;break
                q=new
            if q<=0: raise ValueError("costs exhaust capital")
            turn=float(np.abs(q*w-drift).sum())
            prev=w.copy()
        else:
            prev=drift
        net=pre*q-1;nav*=1+net
        rows.append((gross,carry,turn,1-q,net,nav,float(np.abs(prev).sum())))
    return pd.DataFrame(rows,index=px.index,columns=["gross_return","carry","turnover","trade_cost","net_return","nav","gross_exposure"])

def followup(px):
    if tuple(px.columns)!=UNIVERSE or not px.index.is_unique or not px.index.is_monotonic_increasing: raise ValueError("invalid panel")
    if not np.isfinite(px.to_numpy()).all() or (px<=0).any().any(): raise ValueError("invalid prices")
    s=relative_signals(px); rows=[]; activity=[]
    for split,start,end in [("validation","2018-01-01","2022-01-01"),("exploratory_test","2022-01-01","2026-01-01")]:
        p=px.loc[(px.index>=start)&(px.index<end)]
        if p.empty: continue
        for name,signal in s.items():
            ss=signal.loc[p.index];w=weights(ss)
            activity.append(dict(split=split,strategy=name,days=len(p),nonconstant_days=int((ss.nunique(axis=1)>1).sum())))
            for frequency in ("daily","weekly"):
                for scenario,frictions in [("frictionless",(0,0,0,0)),("baseline",(5,2,100,300))]:
                    l=scheduled_ledger(p,w,frequency,*frictions)
                    rows.append(dict(split=split,strategy=name,frequency=frequency,scenario=scenario,**metrics(l)))
        cash=scheduled_ledger(p,p*0,"weekly")
        rows.append(dict(split=split,strategy="cash",frequency="none",scenario="baseline",**metrics(cash)))
    return pd.DataFrame(rows),pd.DataFrame(activity)
