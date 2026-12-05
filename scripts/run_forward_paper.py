"""Manual or scheduled forward-only paper evaluation. Never submits orders."""
import argparse,json,subprocess
from pathlib import Path
import pandas as pd
from alpha_research.paper_forward import SPEC,freeze,advance,export_reports,current_session
from alpha_research.multi_asset_study import UNIVERSE

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['freeze','daily','report']);p.add_argument('--root',type=Path,default=Path('data/paper_2027'));p.add_argument('--out',type=Path,default=Path('data/paper_reports'));p.add_argument('--prices',type=Path);a=p.parse_args()
    if a.action=='report': print(json.dumps(export_reports(a.root,a.out),indent=2));return
    commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    if subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],text=True).strip(): raise SystemExit('commit reviewed code before running paper evaluation')
    if a.action=='daily':
        session,_=current_session()
        if session is None or not pd.Timestamp(SPEC['start'])<=session<=pd.Timestamp(SPEC['end']): print('No eligible prospective session today.');return
        if not (a.root/'manifest.json').exists(): raise SystemExit('freeze before start; no late registration')
        journal=a.root/'journal.json'
        if journal.exists() and json.loads(journal.read_text())[-1]['last_date']==str(session.date()):
            print('Session already recorded.');return
    if a.prices:
        px=pd.read_csv(a.prices,index_col='date',parse_dates=True);source='user-supplied adjusted close CSV'
    else:
        import yfinance as yf
        end=SPEC['training_cutoff'] if a.action=='freeze' else str((session+pd.Timedelta(days=1)).date())
        start='2010-01-01' if a.action=='freeze' else str((session-pd.Timedelta(days=250)).date())
        px=yf.download(list(UNIVERSE),start=start,end=end,auto_adjust=True,progress=False,threads=False)['Close'];source='Yahoo Finance adjusted closes via yfinance'
    px=px.reindex(columns=UNIVERSE);px.index=pd.to_datetime(px.index).tz_localize(None)
    if a.action=='freeze': print(json.dumps(freeze(px,a.root,commit,source),indent=2))
    else:
        advance(px,a.root,commit,source);print(json.dumps(export_reports(a.root,a.out),indent=2))
if __name__=='__main__': main()
