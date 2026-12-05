"""Post-holdout audit, without changing model parameters or strategy rules."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from alpha_research.multi_asset_study import UNIVERSE, fit_models, weights, ledger, metrics


def audit(px, out):
    out.mkdir(parents=True, exist_ok=True)
    f, train, models = fit_models(px)
    pred = {k: pd.Series(m.predict(f), index=f.index).unstack().reindex_like(px) for k,m in models.items()}
    model = models['lightgbm']
    booster = model.booster_
    names = booster.feature_name()
    importance = pd.DataFrame({'feature': names, 'split_count': booster.feature_importance('split'), 'gain': booster.feature_importance('gain')})
    importance.to_csv(out/'lightgbm_feature_importance.csv', index=False)
    rows=[]; ranges=[]; costs=[]
    for split,start,end in [('train','2010-01-01','2018-01-01'),('validation','2018-01-01','2022-01-01'),('test','2022-01-01','2026-01-01')]:
        p=px.loc[(px.index>=start)&(px.index<end)]
        sf=f.loc[(f.index.get_level_values(0)>=start)&(f.index.get_level_values(0)<end)]
        for name in f.columns:
            a=train[name]; b=sf[name]
            ranges.append(dict(split=split,feature=name,train_min=a.min(),train_max=a.max(),period_min=b.min(),period_max=b.max(),outside_train_fraction=((b<a.min())|(b>a.max())).mean()))
        for name,s in pred.items():
            ps=s.loc[p.index].dropna(); nun=ps.nunique(axis=1); spread=ps.max(axis=1)-ps.min(axis=1)
            rows.append(dict(split=split,model=name,complete_signal_days=len(ps),constant_signal_days=int((nun<=1).sum()),mean_cross_sectional_range=spread.mean(),max_cross_sectional_range=spread.max(),active_target_days=int((nun>1).sum()),distinct_predictions=int(np.unique(ps.to_numpy()).size)))
        if split=='test':
            raw={'momentum':px.pct_change(60,fill_method=None),'mean_reversion':-px.pct_change(5,fill_method=None),**pred}
            raw['ensemble']=sum(x.rank(axis=1,pct=True) for x in raw.values())/4
            vol=px.pct_change(fill_method=None).rolling(20).std()
            for name,s in raw.items():
                w=weights(s.loc[p.index],vol.loc[p.index] if name=='ensemble' else None)
                for scenario,frictions in [('frictionless',(0,0,0,0)),('slippage_and_borrow',(0,2,100,300)),('baseline',(5,2,100,300))]:
                    costs.append(dict(strategy=name,scenario=scenario,**metrics(ledger(p,w,*frictions))))
    pd.DataFrame(rows).to_csv(out/'signal_activity.csv',index=False)
    pd.DataFrame(ranges).to_csv(out/'feature_coverage.csv',index=False)
    pd.DataFrame(costs).to_csv(out/'friction_decomposition.csv',index=False)
    meta=dict(input_sha256=hashlib.sha256(px.to_csv().encode()).hexdigest(),rows=len(px),start=str(px.index[0]),end=str(px.index[-1]),lightgbm_trees=booster.num_trees(),numpy=np.__version__,pandas=pd.__version__)
    (out/'diagnostic_provenance.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(pd.DataFrame(rows).to_string(index=False)); print(importance.to_string(index=False)); print(pd.DataFrame(costs)[['strategy','scenario','cagr','sharpe']].to_string(index=False)); print('Diagnostics:',out)


def main():
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True);g.add_argument('--download',action='store_true');g.add_argument('--prices',type=Path);g.add_argument('--synthetic',action='store_true');p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.download:
        import yfinance as yf
        px=yf.download(list(UNIVERSE),start='2010-01-01',end='2026-01-01',auto_adjust=True,progress=False,threads=False)['Close'].reindex(columns=UNIVERSE)
    elif a.synthetic:
        rng=np.random.default_rng(17); dates=pd.bdate_range('2010-01-01','2025-12-31');px=pd.DataFrame(100*np.exp(np.cumsum(rng.normal(0,.01,(len(dates),len(UNIVERSE))),axis=0)),index=dates,columns=UNIVERSE)
    else:
        px=pd.read_csv(a.prices,index_col='date',parse_dates=True).reindex(columns=UNIVERSE)
    px.index=pd.to_datetime(px.index).tz_localize(None);px=px.sort_index()
    if not px.index.is_unique or not np.isfinite(px.to_numpy()).all() or (px<=0).any().any(): raise ValueError('invalid price panel')
    if any((px.index.year==year).sum()<240 for year in range(2010,2026)): raise ValueError('insufficient price coverage')
    audit(px,a.out)

if __name__=='__main__': main()
