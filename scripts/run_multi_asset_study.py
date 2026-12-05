"""Run fixed-specification study; use authorised adjusted prices, never commit raw quotes."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from alpha_research.multi_asset_study import UNIVERSE, study, metrics
from alpha_research.market_diagnostics import block_intervals, factor_attribution

p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True);g.add_argument('--prices',type=Path);g.add_argument('--download',action='store_true');g.add_argument('--synthetic',action='store_true');p.add_argument('--out',type=Path,required=True);a=p.parse_args()
if a.download:
    import yfinance as yf
    raw=yf.download(list(UNIVERSE),start='2010-01-01',end='2026-01-01',auto_adjust=True,progress=False,threads=False)
    px=raw['Close'].reindex(columns=UNIVERSE);source='Yahoo Finance via yfinance; adjusted close; user responsible for terms'
elif a.synthetic:
    rng=np.random.default_rng(17); dates=pd.bdate_range('2010-01-01','2025-12-31');px=pd.DataFrame(100*np.exp(np.cumsum(rng.normal(0,.01,(len(dates),len(UNIVERSE))),axis=0)),index=dates,columns=UNIVERSE);source='SYNTHETIC — NOT MARKET PERFORMANCE'
else:
    px=pd.read_csv(a.prices,index_col='date',parse_dates=True).reindex(columns=UNIVERSE);source='User-supplied adjusted prices; verify provenance independently'
px.index=pd.to_datetime(px.index).tz_localize(None);px=px.sort_index();out=a.out;out.mkdir(parents=True,exist_ok=True)
if any((px.index.year==year).sum()<240 for year in range(2010,2026)):
    raise ValueError('insufficient observations in at least one calendar year; inspect source coverage')
if px.index.to_series().diff().max()>pd.Timedelta(days=7):
    raise ValueError('unexpected gap in price history; inspect source coverage')
results,summary,sensitivity=study(px)
summary.to_csv(out/'metrics.csv',index=False);sensitivity.to_csv(out/'cost_sensitivity.csv',index=False)
(out/'provenance.json').write_text(json.dumps(dict(source=source,rows=len(px),assets=list(px.columns),start=str(px.index[0]),end=str(px.index[-1]),input_sha256=hashlib.sha256(px.to_csv().encode()).hexdigest(),pandas=pd.__version__,numpy=np.__version__),indent=2))
net=pd.DataFrame({k[0]:v.net_return for k,v in results.items() if k[1]=='test'});
block_intervals(net).to_csv(out/'bootstrap_intervals.csv',index=False)
factor_attribution(net,px).to_csv(out/'factor_attribution.csv',index=False)
nav=(1+net).cumprod();dd=nav/nav.cummax().clip(lower=1)-1
for name,frame,title in [('equity_curves',nav,'Net growth of $1'),('drawdowns',dd*100,'Drawdown (%)'),('rolling_sharpe',net.rolling(126).mean()/net.rolling(126).std()*np.sqrt(252),'126-day rolling Sharpe')]:
    ax=frame.plot(figsize=(11,6),linewidth=1.2);ax.set_title(title+' | '+('SYNTHETIC' if a.synthetic else 'Historical research'));ax.grid(alpha=.2);ax.figure.tight_layout();ax.figure.savefig(out/(name+'.png'),dpi=150);plt.close(ax.figure)
regimes=pd.Series(np.where(px.SPY.pct_change(60,fill_method=None).shift(2).reindex(net.index)>=0,'Equity uptrend','Equity downtrend'),index=net.index)
rows=[]
for name in net:
    l=results[(name,'test')]
    for regime in regimes.unique():
        r=l.loc[regimes==regime,'net_return'];rows.append(dict(strategy=name,regime=regime,days=len(r),mean_daily_return=r.mean(),daily_volatility=r.std()))
pd.DataFrame(rows).to_csv(out/'regime_summary.csv',index=False)
def heatmap(frame, filename, title, fmt='.2f'):
    fig,ax=plt.subplots(figsize=(max(8,frame.shape[1]*.85),max(4,frame.shape[0]*.6)))
    mat=frame.to_numpy(dtype=float);lim=max(abs(np.nanmin(mat)),abs(np.nanmax(mat)),1e-8)
    im=ax.imshow(mat,cmap='RdBu',vmin=-lim,vmax=lim,aspect='auto')
    ax.set_xticks(range(frame.shape[1]),frame.columns,rotation=35,ha='right');ax.set_yticks(range(frame.shape[0]),frame.index)
    for i in range(frame.shape[0]):
        for j in range(frame.shape[1]):
            val=mat[i,j]
            if np.isfinite(val):ax.text(j,i,format(val,fmt),ha='center',va='center',fontsize=8,color='white' if abs(val)>.6*lim else 'black')
    fig.colorbar(im,ax=ax);ax.set_title(title+' | '+('SYNTHETIC' if a.synthetic else 'Historical research'));fig.tight_layout();fig.savefig(out/(filename+'.png'),dpi=150);plt.close(fig)
monthly=(1+net['ensemble']).groupby([net.index.year,net.index.month]).prod()-1
heatmap(monthly.unstack()*100,'monthly_ensemble','Ensemble monthly net return (%)','.1f')
heatmap(sensitivity[sensitivity.strategy=='ensemble'].pivot(index='borrow_bps',columns='cost_bps',values='sharpe'),'cost_sensitivity','Ensemble Sharpe: borrow (rows) vs trade cost (columns), bps')
heatmap(px.pct_change(fill_method=None).reindex(net.index).corr(),'asset_correlations','Holdout daily asset-return correlations')
# Human-readable results, with explicit source and limitations.
lines=['# Multi-asset study results', '', '**Source:** '+source, '', 'Historical holdout: 2022–2025. All five strategies and both benchmarks are reported. These results are research, not live trading performance.', '', '| Strategy | Days | CAGR | Volatility | Sharpe (zero RF) | Max drawdown | Mean daily turnover |', '|---|---:|---:|---:|---:|---:|---:|']
for row in summary[summary.split=='test'].itertuples():
    lines.append(f'| {row.strategy} | {row.days} | {row.cagr:.2%} | {row.volatility:.2%} | {row.sharpe:.2f} | {row.max_drawdown:.2%} | {row.mean_daily_turnover:.2%} |')
lines+=['','Baseline frictions: 5 bps transaction cost, 2 bps slippage, 100 bps annual borrow, 300 bps negative cash financing. Cash earns zero. Fixed retrospective ETF universe introduces selection bias.', '', 'See bootstrap_intervals.csv for marginal 95% moving-block intervals (not multiple-testing-adjusted) and factor_attribution.csv for descriptive ETF-return exposures with HAC errors. No claim of persistent alpha. Raw price data are not published.']
(out/'study_summary.md').write_text('\n'.join(lines)+'\n')
print(source);print(summary.round(4).to_string(index=False));print('Reports:',out)
