"""Local interactive research dashboard. Run from repo root with Streamlit."""
from pathlib import Path
import json
import pandas as pd
import streamlit as st

ROOT=Path(__file__).resolve().parents[1]
st.set_page_config(page_title='Systematic Alpha | Research',layout='wide')
st.title('Systematic Alpha Research')
st.caption('Sachin · Individual research · Historical simulations and prospective paper observations are distinct.')
page=st.sidebar.radio('Research desk',['Historical study','Relative-value follow-up','Credit & risk','Forward paper ledger'])

def csv(path):
    p=ROOT/path
    if not p.exists(): st.info(f'Not generated: {path}');return None
    return pd.read_csv(p)

def json_file(path):
    p=ROOT/path
    if not p.exists(): st.info(f'Not generated: {path}');return None
    return json.loads(p.read_text())

if page=='Historical study':
    st.subheader('Original 14-ETF research');st.warning('Historical backtests, not actual trades. Includes negative results.')
    df=csv('reports/multi_asset/metrics.csv')
    if df is not None:
        if 'split' in df: df=df[df.split==st.selectbox('Evaluation window',df.split.unique())]
        st.dataframe(df,use_container_width=True,hide_index=True)
        if {'strategy','cagr'}<=set(df): st.bar_chart(df.set_index('strategy')['cagr'])
    for name in ['equity_curves','drawdowns','cost_sensitivity','rolling_sharpe']:
        p=ROOT/f'reports/multi_asset/{name}.png'
        if p.exists(): st.image(str(p))
    for path in ['bootstrap_intervals','factor_attribution','regime_summary']:
        st.subheader(path.replace('_',' ').title());df=csv(f'reports/multi_asset/{path}.csv')
        if df is not None: st.dataframe(df,hide_index=True)
elif page=='Relative-value follow-up':
    st.subheader('Exploratory relative-value study');st.warning('Both periods were inspected. No independent forward performance or persistent alpha claim.')
    df=csv('reports/relative_value/followup_metrics.csv')
    if df is not None:
        df=df[df.scenario==st.selectbox('Cost scenario',df.scenario.unique(),index=list(df.scenario.unique()).index('baseline'))]
        st.dataframe(df,hide_index=True)
        d=df[df.strategy=='relative_lightgbm'];st.bar_chart(d.pivot(index='split',columns='frequency',values='cagr'))
elif page=='Credit & risk':
    st.subheader('Credit proxy research and constrained allocation');st.caption('Fixed-date risk illustrations, not strategy backtests. Rates-hedged ETF proxies are not OAS or DV01.')
    r=json_file('data/credit_risk/risk_summary.json')
    if r:
        st.info(r['status']+' · '+r['source']+' · '+r['as_of'])
        for col,k in zip(st.columns(2),['unconstrained','factor_neutral']):
            col.markdown('**'+k.replace('_',' ').title()+'**');col.metric('Annualised model volatility',f"{r[k]['annualised_volatility']:.2%}");col.metric('Historical 95% VaR (daily loss)',f"{r[k]['historical']['var']:.2%}");col.metric('Historical 95% ES (daily loss)',f"{r[k]['historical']['expected_shortfall']:.2%}")
        for f in ['illustrative_weights','factor_exposures','credit_predictive_associations','unconstrained_stress','factor_neutral_stress']:
            st.subheader(f.replace('_',' ').title());d=csv(f'data/credit_risk/{f}.csv')
            if d is not None: st.dataframe(d,hide_index=True)
else:
    st.subheader('Forward-only paper evaluation · 2027');st.caption('Hypothetical capital; no broker connection. Missing sessions invalidate uninterrupted coverage.')
    m=json_file('data/paper_2027/manifest.json')
    if m: st.json(m)
    df=csv('data/paper_reports/daily_paper_ledger.csv')
    if df is None: st.info('No prospective P&L yet. A frozen model does not establish performance.')
    else:
        df=df.set_index('date');a,b,c=st.columns(3);a.metric('Net paper return',f"{df.nav.iloc[-1]-1:.2%}");b.metric('Sessions recorded',len(df));c.metric('Drawdown',f"{(df.nav/df.nav.cummax().clip(lower=1)-1).min():.2%}")
        st.line_chart(df.nav);st.bar_chart(df.turnover);st.dataframe(df)
        w=csv('data/paper_reports/positions.csv')
        if w is not None: st.bar_chart(w.iloc[-1].drop('date').astype(float))
