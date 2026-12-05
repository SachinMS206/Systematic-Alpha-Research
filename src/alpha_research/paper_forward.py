"""Forward-only local paper ledger. No broker connection, orders or real capital."""
from __future__ import annotations
import hashlib,json,os,tempfile,platform
from importlib.metadata import version
from pathlib import Path
import numpy as np
import pandas as pd
from .multi_asset_study import UNIVERSE, weights
from .relative_value_followup import relative_features
from lightgbm import LGBMRegressor,Booster

SPEC={'start':'2027-01-01','end':'2027-12-31','training_cutoff':'2018-01-01','universe':list(UNIVERSE),
      'frequency':'weekly_first_session_decision_next_close_execution','cost_bps':5.,'slippage_bps':2.,'borrow_bps':100.,'financing_bps':300.,
      'model':{'n_estimators':100,'num_leaves':7,'max_depth':3,'learning_rate':.03,'min_child_samples':100,'random_state':17,'n_jobs':2,'verbosity':-1},
      'features':['mom5','mom20','mom60','mom120','vol20','vol60'],'target':'t+1 to t+6 cross-sectional demeaned return','benchmark':'zero-interest cash','calendar':'XNYS'}

def utc_now():
    return pd.Timestamp.now(tz="UTC")

def environment():
    return {'python':platform.python_version(),**{name:version(name) for name in ('numpy','pandas','lightgbm','exchange-calendars')}}

def digest(data): return hashlib.sha256(data).hexdigest()
def encode(obj): return json.dumps(obj,sort_keys=True,indent=2,allow_nan=False).encode()
def atomic(path,data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f: f.write(data);f.flush();os.fsync(f.fileno())
        os.replace(name,path)
    finally:
        if os.path.exists(name): os.unlink(name)

def validate(px):
    if tuple(px.columns)!=UNIVERSE or not isinstance(px.index,pd.DatetimeIndex) or px.index.tz is not None or not px.index.equals(px.index.normalize()) or not px.index.is_unique or not px.index.is_monotonic_increasing: raise ValueError('invalid price panel schema')
    if px.empty or not np.isfinite(px.to_numpy()).all() or (px<=0).any().any(): raise ValueError('complete positive prices required')
    return px

def freeze(px,root,commit,source):
    px=validate(px); root=Path(root)
    if root.exists(): raise FileExistsError('freeze directory already exists; do not overwrite')
    if len(commit)!=40 or any(c not in '0123456789abcdef' for c in commit): raise ValueError('full Git commit required')
    if utc_now().tz_localize(None).normalize()>=pd.Timestamp(SPEC['start']): raise ValueError('registration window closed; create a separately dated protocol')
    train_px=px.loc[px.index<SPEC['training_cutoff']]; dates=train_px.index
    if len(dates)<1500 or dates[0]>pd.Timestamp('2010-01-08') or dates[-1]<pd.Timestamp('2017-12-26'): raise ValueError('incomplete frozen training window')
    f=relative_features(train_px); y=train_px.shift(-6)/train_px.shift(-1)-1; y=y.sub(y.mean(axis=1),axis=0).stack().rename('y')
    train=f.join(y).dropna().loc[lambda z:z.index.get_level_values(0)<=dates[-7]]
    model=LGBMRegressor(**SPEC['model']); model.fit(train[SPEC['features']],train.y)
    data=train_px.to_csv(index_label='date').encode(); model_bytes=model.booster_.model_to_string().encode()
    manifest={'spec':SPEC,'code_commit':commit,'source':source,'frozen_at_utc':utc_now().isoformat(),'training_sha256':digest(data),'model_sha256':digest(model_bytes),'environment':environment(),'training_rows':len(train)}
    root.mkdir(parents=True,mode=0o700); atomic(root/'training.csv',data);atomic(root/'model.txt',model_bytes);atomic(root/'manifest.json',encode(manifest))
    return manifest

def load_frozen(root):
    root=Path(root); raw=(root/'manifest.json').read_bytes(); m=json.loads(raw)
    if m['environment']!=environment(): raise ValueError('research environment differs from frozen protocol')
    if m['spec']!=SPEC or digest((root/'training.csv').read_bytes())!=m['training_sha256'] or digest((root/'model.txt').read_bytes())!=m['model_sha256']: raise ValueError('frozen artifacts changed')
    return m,digest(raw),Booster(model_file=str(root/'model.txt'))

def step(state,date,asset_returns,signal_weights,decision,manifest_sha):
    """One completed session: execute only prior pending weights, then queue today's decision."""
    date=str(pd.Timestamp(date).date()); n=len(UNIVERSE); r=np.asarray(asset_returns,float); target=np.asarray(signal_weights,float)
    if r.shape!=(n,) or target.shape!=(n,) or not np.isfinite(r).all() or (r<=-1).any() or not np.isfinite(target).all() or np.abs(target).sum()>1+1e-9 or abs(target.sum())>1e-9: raise ValueError('invalid daily inputs')
    if state and (state['manifest_sha256']!=manifest_sha or state['last_date']>=date): raise ValueError('duplicate/reordered session or changed specification')
    prev=np.asarray(state['weights'] if state else np.zeros(n)); pending=state['pending'] if state else None; nav=state['nav'] if state else 1.
    gross=float(prev@r); carry=(np.maximum(-prev,0).sum()*SPEC['borrow_bps']+max(prev.sum()-1,0)*SPEC['financing_bps'])/252/1e4
    pre=1+gross-carry
    if pre<=0: raise ValueError('paper insolvency')
    drift=prev*(1+r)/pre; q=1.; turnover=0.
    if pending is not None:
        desired=np.asarray(pending,float); rate=(SPEC['cost_bps']+SPEC['slippage_bps'])/1e4
        for _ in range(30):
            nxt=1-rate*np.abs(q*desired-drift).sum()
            if abs(nxt-q)<1e-12: q=nxt;break
            q=nxt
        if q<=0: raise ValueError('paper insolvency after friction')
        turnover=float(np.abs(q*desired-drift).sum()); drift=desired
    net=pre*q-1; nav*=1+net
    row={'date':date,'gross_return':gross,'carry':float(carry),'turnover':turnover,'trade_cost':1-q,'net_return':net,'nav':nav,'gross_exposure':float(np.abs(drift).sum()),'net_exposure':float(drift.sum()),'executed':pending is not None,'decision':bool(decision),'weights':drift.tolist(),'pending':target.tolist() if decision else None}
    return {'manifest_sha256':manifest_sha,'last_date':date,'weights':row['weights'],'pending':row['pending'],'nav':nav,'row':row}

def current_session(now=None):
    import exchange_calendars as xc
    cal=xc.get_calendar('XNYS',start='2026-01-01',end='2028-01-31'); now=utc_now() if now is None else pd.Timestamp(now)
    if now.tzinfo is None: raise ValueError('timezone-aware clock required')
    # Process only the same New York civil day, >=30 minutes after official close.
    day=now.tz_convert('America/New_York').date().isoformat(); session=pd.Timestamp(day)
    if session<cal.first_session or session>cal.last_session: return None,cal
    if not cal.is_session(session) or now<cal.session_close(session)+pd.Timedelta(minutes=30): return None,cal
    return session,cal

def advance(px,root,commit,source,now=None):
    """Commit one real-time observation only; no historical catch-up. Atomic journal is source of truth."""
    root=Path(root); px=validate(px); m,sha,model=load_frozen(root); session,cal=current_session(now)
    if session is None: raise ValueError('not an eligible completed exchange session today')
    if not pd.Timestamp(SPEC['start'])<=session<=pd.Timestamp(SPEC['end']): raise ValueError('outside frozen prospective window')
    if commit!=m['code_commit']: raise ValueError('code commit differs from frozen protocol')
    if px.index[-1]!=session: raise ValueError('latest quote date differs from current session')
    prev_session=pd.Timestamp(cal.previous_session(session)).tz_localize(None)
    if len(px)<121 or px.index[-2]!=prev_session: raise ValueError('missing prior trading session or lookback')
    # Check exchange sessions over lookback to avoid silently skipping missing dates.
    expected=cal.sessions_in_range(px.index[-121],session).tz_localize(None)
    if not px.index[-121:].equals(expected): raise ValueError('missing/extra sessions in lookback')
    lock=root/'advance.lock'
    try: lock.mkdir()
    except FileExistsError: raise RuntimeError('ledger locked; investigate prior process before removing lock')
    try:
        path=root/'journal.json'; journal=json.loads(path.read_text()) if path.exists() else []
        if journal and journal[-1]['last_date']==str(session.date()): return journal[-1] # safe retry
        first=pd.Timestamp(cal.date_to_session(pd.Timestamp(SPEC['start']),direction='next')).tz_localize(None)
        expected_date=first if not journal else pd.Timestamp(cal.next_session(pd.Timestamp(journal[-1]['last_date']))).tz_localize(None)
        if session!=expected_date: raise ValueError('missed prospective session; do not backfill or restart this trial silently')
        f=relative_features(px); latest=f.loc[session,SPEC['features']].reindex(UNIVERSE)
        if not np.isfinite(latest.to_numpy()).all(): raise ValueError('invalid latest features')
        prediction=model.predict(latest); target=weights(pd.DataFrame([prediction],index=[session],columns=UNIVERSE)).iloc[0]
        decision=session.to_period('W-SUN')!=prev_session.to_period('W-SUN')
        row=step(journal[-1] if journal else None,session,(px.iloc[-1]/px.iloc[-2]-1).to_numpy(),target.to_numpy(),decision,sha)
        data=px.to_csv(index_label='date').encode(); row['input_sha256']=digest(data);row['captured_at_utc']=utc_now().isoformat();row['source']=source;row['prediction']=prediction.tolist()
        # Private local price snapshot retained for reproducibility; no raw data published.
        atomic(root/'snapshots'/f'{session.date()}.csv',data);journal.append(row);atomic(path,encode(journal))
        return row
    finally: lock.rmdir()

def export_reports(root,out):
    root=Path(root); out=Path(out); j=json.loads((root/'journal.json').read_text()); out.mkdir(parents=True,exist_ok=True)
    rows=[{k:v for k,v in item['row'].items() if k not in ('weights','pending')}|{'input_sha256':item['input_sha256'],'captured_at_utc':item['captured_at_utc']} for item in j]
    pd.DataFrame(rows).to_csv(out/'daily_paper_ledger.csv',index=False)
    pd.DataFrame([dict(date=item['last_date'],**dict(zip(UNIVERSE,item['weights']))) for item in j]).to_csv(out/'positions.csv',index=False)
    df=pd.DataFrame(rows); r=df.net_return; nav=df.nav; sd=float(r.std()) if len(r)>1 else 0.
    summary={'status':'Prospective paper only; no real trades','sessions':len(df),'as_of':rows[-1]['date'],'net_return':float(nav.iloc[-1]-1),'max_drawdown':float((nav/nav.cummax().clip(lower=1)-1).min()),'mean_daily_turnover':float(df.turnover.mean()),'annualised_volatility':float(sd*np.sqrt(252)) if len(r)>1 else None,'annualised_sharpe_zero_rf':float(r.mean()/sd*np.sqrt(252)) if sd>0 else None,'cash_reference_return':0.}
    atomic(out/'daily_summary.json',encode(summary));return summary
