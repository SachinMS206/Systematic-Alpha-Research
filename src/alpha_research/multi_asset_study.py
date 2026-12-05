"""Fixed-specification, daily multi-asset research; independent of hackathon data."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMRegressor

UNIVERSE = ('SPY','QQQ','IWM','HYG','LQD','JNK','TLT','IEF','SHY','GLD','SLV','USO','EEM','EMB')
VALIDATION_START = '2018-01-01'
TEST_START = '2022-01-01'
END = '2026-01-01'  # exclusive; full calendar years only


def features(px):
    r = px.pct_change(fill_method=None)
    f = {f'mom{n}':px.pct_change(n, fill_method=None) for n in (5,20,60,120)}
    f['vol20'] = r.rolling(20).std()
    f['vol60'] = r.rolling(60).std()
    # Tradable price proxies, not directly observed credit spreads or yields.
    for name, a, b in [('credit_proxy','HYG','LQD'),('duration_proxy','TLT','SHY'),('equity_proxy','SPY','SHY')]:
        s = f['mom20'][a]-f['mom20'][b]
        f[name] = pd.DataFrame({c:s for c in px.columns})
    return pd.concat({k:v.stack() for k,v in f.items()},axis=1).dropna()


def weights(signal, vol=None):
    out = pd.DataFrame(0.,index=signal.index,columns=signal.columns)
    k = signal.shape[1]//3
    for date,row in signal.dropna().iterrows():
        if row.nunique()<2: continue
        order = row.sort_values(kind='stable').index
        for names,sign in [(order[:k],-1),(order[-k:],1)]:
            w = pd.Series(1.,index=names) if vol is None else 1/vol.loc[date,names].clip(lower=.002)
            out.loc[date,names] = sign*.5*w/w.sum()
    return out


def fit_models(px):
    """Fit the original frozen models; shared by backtest and diagnostics."""
    f = features(px)
    # Signal observed at t; next-close execution, then t+1 to t+2 return.
    y = (px.shift(-2)/px.shift(-1)-1).stack().rename('y')
    lab = f.join(y).dropna()
    dates = px.index[px.index<pd.Timestamp(VALIDATION_START)]
    if len(dates)<252: raise ValueError('insufficient pre-validation history')
    train = lab.loc[lab.index.get_level_values(0)<=dates[-3]]
    if len(train)<1000: raise ValueError('insufficient labelled training rows')
    models = {'ridge':make_pipeline(StandardScaler(),Ridge(alpha=100)),
              'lightgbm':LGBMRegressor(n_estimators=100,num_leaves=7,max_depth=3,learning_rate=.03,min_child_samples=100,random_state=17,n_jobs=2,verbosity=-1)}
    for model in models.values():
        model.fit(train[f.columns],train.y)
    return f, train, models


def signals(px):
    f, train, models = fit_models(px)
    s = {'momentum':px.pct_change(60,fill_method=None), 'mean_reversion':-px.pct_change(5,fill_method=None)}
    for name,model in models.items():
        s[name] = pd.Series(model.predict(f),index=f.index).unstack().reindex_like(px)
    s['ensemble'] = sum(s[k].rank(axis=1,pct=True) for k in s)/4
    vol=px.pct_change(fill_method=None).rolling(20).std()
    return {k:weights(v,vol if k=='ensemble' else None) for k,v in s.items()}


def ledger(px, target, cost_bps=5., slippage_bps=2., borrow_bps=100., financing_bps=300.):
    """Close-to-close ledger; transaction costs on drift-adjusted turnover.

    Financing charged only on negative cash; short proceeds assumed to earn zero.
    Borrow applied daily to prior short exposure (252-day convention).
    """
    if min(cost_bps,slippage_bps,borrow_bps,financing_bps)<0: raise ValueError('negative friction')
    if not target.index.equals(px.index) or not target.columns.equals(px.columns): raise ValueError('unaligned target')
    if not np.isfinite(target.to_numpy()).all(): raise ValueError('invalid target')
    if not np.isfinite(px.to_numpy()).all() or (px<=0).any().any(): raise ValueError('invalid prices')
    prev=np.zeros(px.shape[1]); nav=1.; rows=[]
    for r,w in zip(px.pct_change(fill_method=None).fillna(0).to_numpy(),target.shift(1).fillna(0).to_numpy()):
        gross=float(prev@r)
        carry=(np.maximum(-prev,0).sum()*borrow_bps+max(prev.sum()-1,0)*financing_bps)/252/1e4
        pre=1+gross-carry
        if pre<=0: raise ValueError('insolvency')
        drift=prev*(1+r)/pre
        # Solve post-cost NAV fraction q = 1 - rate * |q*w - drift|_1.
        rate=(cost_bps+slippage_bps)/1e4; q=1.
        for _ in range(30):
            q_new=1-rate*np.abs(q*w-drift).sum()
            if abs(q_new-q)<1e-12: q=q_new; break
            q=q_new
        if q<=0: raise ValueError('costs exhaust capital')
        turn=float(np.abs(q*w-drift).sum()); net=pre*q-1; nav*=1+net
        rows.append((gross,carry,turn,1-q,net,nav,float(np.abs(w).sum())))
        prev=w.copy()
    return pd.DataFrame(rows,index=px.index,columns=['gross_return','carry','turnover','trade_cost','net_return','nav','gross_exposure'])


def metrics(l):
    r=l.net_return; nav=(1+r).cumprod(); sd=r.std(); downside=np.sqrt(np.mean(np.minimum(r,0)**2)); n=len(r)
    dd=(nav/nav.cummax().clip(lower=1)-1).min()
    return dict(days=n,total_return=nav.iloc[-1]-1,cagr=nav.iloc[-1]**(252/n)-1,volatility=sd*np.sqrt(252),sharpe=r.mean()/sd*np.sqrt(252) if sd>0 else np.nan,sortino=r.mean()/downside*np.sqrt(252) if downside>0 else np.nan,max_drawdown=dd,mean_daily_turnover=l.turnover.mean(),worst_day=r.min(),positive_days=(r>0).mean())


def study(px):
    if not px.index.is_unique or not px.index.is_monotonic_increasing or tuple(px.columns)!=UNIVERSE: raise ValueError('expected sorted unique dates and fixed universe in order')
    if not np.isfinite(px.to_numpy()).all() or (px<=0).any().any(): raise ValueError('invalid or missing price')
    if px.index[0]>pd.Timestamp('2010-02-01') or px.index[-1]<pd.Timestamp('2025-12-20'): raise ValueError('need 2010–2025 coverage')
    px=px.loc[(px.index>='2010-01-01')&(px.index<END)]
    w=signals(px)
    w['equal_weight']=pd.DataFrame(1/len(UNIVERSE),index=px.index,columns=px.columns)
    w['spy']=pd.DataFrame(0.,index=px.index,columns=px.columns);w['spy']['SPY']=1.
    results={}; rows=[]; sensitivity=[]
    for name,target in w.items():
        for split,start,end in [('validation',VALIDATION_START,TEST_START),('test',TEST_START,END)]:
            # Start each evaluation in cash; do not inherit an uncharged position.
            p=px.loc[(px.index>=start)&(px.index<end)]; t=target.loc[p.index]
            l=ledger(p,t);results[(name,split)]=l;rows.append(dict(strategy=name,split=split,**metrics(l)))
            if split=='test':
                for cost in (0,5,10,25):
                    for borrow in (50,100,300):
                        sensitivity.append(dict(strategy=name,cost_bps=cost,borrow_bps=borrow,**metrics(ledger(p,t,cost_bps=cost,borrow_bps=borrow))))
    return results,pd.DataFrame(rows),pd.DataFrame(sensitivity)
