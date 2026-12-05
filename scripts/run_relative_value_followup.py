"""Exploratory follow-up, not a fresh holdout."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from alpha_research.relative_value_followup import followup
from alpha_research.multi_asset_study import UNIVERSE

def main():
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--download",action="store_true");g.add_argument("--prices",type=Path);g.add_argument("--synthetic",action="store_true")
    p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.download:
        import yfinance as yf
        px=yf.download(list(UNIVERSE),start="2010-01-01",end="2026-01-01",auto_adjust=True,progress=False,threads=False)["Close"].reindex(columns=UNIVERSE)
        source="Yahoo Finance adjusted close via yfinance"
    elif a.synthetic:
        rng=np.random.default_rng(17); dates=pd.bdate_range("2010-01-01","2025-12-31")
        px=pd.DataFrame(100*np.exp(np.cumsum(rng.normal(0,.01,(len(dates),len(UNIVERSE))),axis=0)),index=dates,columns=UNIVERSE);source="SYNTHETIC"
    else:
        px=pd.read_csv(a.prices,index_col="date",parse_dates=True).reindex(columns=UNIVERSE);source="User-supplied adjusted prices"
    px.index=pd.to_datetime(px.index).tz_localize(None);px=px.sort_index().loc["2010":"2025"]
    if any((px.index.year==year).sum()<240 for year in range(2010,2026)): raise ValueError("insufficient coverage")
    summary,activity=followup(px);a.out.mkdir(parents=True,exist_ok=True)
    summary.to_csv(a.out/"followup_metrics.csv",index=False);activity.to_csv(a.out/"followup_signal_activity.csv",index=False)
    (a.out/"followup_provenance.json").write_text(json.dumps(dict(source=source,input_sha256=hashlib.sha256(px.to_csv().encode()).hexdigest(),rows=len(px),start=str(px.index[0]),end=str(px.index[-1]),status="EXPLORATORY: previously inspected historical periods",numpy=np.__version__,pandas=pd.__version__),indent=2))
    print("EXPLORATORY, NOT FRESH HOLDOUT:",source)
    print(summary.loc[(summary.split=="exploratory_test")&(summary.scenario=="baseline"),["strategy","frequency","cagr","sharpe","mean_daily_turnover"]].to_string(index=False))
    print("Reports:",a.out)
if __name__=="__main__": main()
