"""Audit, clean, persist and query the supplied synthetic exports."""
from pathlib import Path
import sqlite3, re, json
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]

def run():
    """Build clean CSVs, SQLite database, query outputs and audit metrics."""
    raw=ROOT/'data/raw'; clean=ROOT/'data/clean'; clean.mkdir(parents=True,exist_ok=True)
    s=pd.read_csv(raw/'subscribers.csv',dtype={'subscriber_id':str})
    r=pd.read_csv(raw/'recharges.csv',dtype={'subscriber_id':str})
    p=pd.read_csv(raw/'plans.csv')
    audit={}
    for name,df in [('subscribers',s),('recharges',r)]:
        audit[name]={'shape':list(df.shape),'dtypes':{c:str(t) for c,t in df.dtypes.items()},
                     'missing':{c:{'count':int(df[c].isna().sum()),'pct':round(float(df[c].isna().mean()*100),3)} for c in df}}
    audit['subscriber_exact_duplicates']=int(s.duplicated().sum()); audit['subscriber_distinct_ids']=int(s.subscriber_id.nunique())
    audit['blank_age']=int(s.age.isna().sum()); audit['impossible_age']=int((~pd.to_numeric(s.age,errors='coerce').between(10,100)) .sum()-s.age.isna().sum())
    audit['blank_payment_mode']=int(s.payment_mode.isna().sum()); audit['raw_city_spellings']=int(s.city.nunique()); audit['raw_auto_renew_spellings']=int(s.auto_renew.nunique()); audit['blank_next_cycle']=int(s.next_cycle_recharge_inr.isna().sum())
    audit['recharge_exact_duplicates']=int(r.duplicated().sum()); audit['recharge_distinct_ids']=int(r.recharge_id.nunique())
    audit['non_numeric_amounts']=int(pd.to_numeric(r.amount_inr,errors='coerce').isna().sum()); audit['raw_status_spellings']=int(r.status.nunique()); audit['orphan_recharges']=int((~r.subscriber_id.isin(s.subscriber_id)).sum())
    s=s.drop_duplicates().copy()
    s['city']=s.city.astype(str).str.strip().str.lower().replace({'bangalore':'bengaluru','bombay':'mumbai','madras':'chennai','calcutta':'kolkata','new delhi':'delhi','hyd':'hyderabad'})
    s['city']=s.city.str.title().replace({'Bengaluru':'Bengaluru'})
    s['auto_renew']=s.auto_renew.astype(str).str.strip().str.lower().replace({'y':'Yes','yes':'Yes','n':'No','no':'No'})
    s.loc[~pd.to_numeric(s.age,errors='coerce').between(10,100),'age']=pd.NA
    for c in ['age','tenure_months','add_on_count','monthly_recharge_inr','hours_watched_per_week','hd_hours_per_week','sports_hours_per_week','channels_watched','support_calls_90d','next_cycle_recharge_inr','churned']:
        s[c]=pd.to_numeric(s[c],errors='coerce')
    r=r.drop_duplicates().copy(); r=r[r.subscriber_id.isin(s.subscriber_id)].copy()
    r['status']=r.status.astype(str).str.strip().str.lower()
    amount=pd.to_numeric(r.amount_inr,errors='coerce'); bad=amount.isna()
    monthly=s.set_index('subscriber_id').monthly_recharge_inr
    r.loc[bad,'amount_inr']=r.loc[bad,'subscriber_id'].map(monthly)
    r['amount_inr']=pd.to_numeric(r.amount_inr,errors='coerce')
    r['recharge_date']=pd.to_datetime(r.recharge_date,errors='coerce').dt.strftime('%Y-%m-%d')
    for name,df in [('subscribers',s),('recharges',r),('plans',p)]: df.to_csv(clean/f'{name}.csv',index=False)
    db=ROOT/'data/tataplay.db'; db.parent.mkdir(exist_ok=True)
    with sqlite3.connect(db) as con:
        s.to_sql('subscribers',con,index=False,if_exists='replace'); r.to_sql('recharges',con,index=False,if_exists='replace'); p.to_sql('plans',con,index=False,if_exists='replace')
        q={}
        q['revenue_by_plan']=pd.read_sql_query("SELECT p.plan_name, ROUND(SUM(r.amount_inr),0) revenue_inr, ROUND(AVG(r.amount_inr),2) average_recharge_inr, COUNT(DISTINCT s.subscriber_id) distinct_subscribers FROM recharges r JOIN subscribers s ON s.subscriber_id=r.subscriber_id JOIN plans p ON p.plan_id=s.plan_id WHERE r.status='success' GROUP BY p.plan_name ORDER BY revenue_inr DESC",con).to_dict('records')
        q['never_successful']=pd.read_sql_query("SELECT s.subscriber_id,s.tenure_months FROM subscribers s LEFT JOIN recharges r ON s.subscriber_id=r.subscriber_id AND r.status='success' WHERE r.recharge_id IS NULL",con).to_dict('records')
        q['city_rankings']=pd.read_sql_query("""WITH totals AS (SELECT s.subscriber_id,s.city,SUM(r.amount_inr) total FROM subscribers s JOIN recharges r ON s.subscriber_id=r.subscriber_id WHERE r.status='success' GROUP BY s.subscriber_id,s.city) SELECT *,RANK() OVER(PARTITION BY city ORDER BY total DESC) rank_pos,DENSE_RANK() OVER(PARTITION BY city ORDER BY total DESC) dense_rank_pos,ROW_NUMBER() OVER(PARTITION BY city ORDER BY total DESC,subscriber_id) row_num FROM totals ORDER BY city,rank_pos,subscriber_id""",con).to_dict('records')
        q['tp00010_running_total']=pd.read_sql_query("SELECT recharge_id,recharge_date,amount_inr,SUM(amount_inr) OVER(ORDER BY recharge_date,recharge_id) running_total FROM recharges WHERE subscriber_id='TP00010' AND status='success' ORDER BY recharge_date,recharge_id",con).to_dict('records')
    audit.update({'clean_subscribers':len(s),'clean_recharges':len(r),'rebuilt_amounts':int(bad.sum()),'city_counts':s.city.value_counts().to_dict(),'auto_renew_counts':s.auto_renew.value_counts().to_dict(),'missing_age_after_clean':int(s.age.isna().sum()),'missing_payment_after_clean':int(s.payment_mode.isna().sum()),'churn_count':int(s.churned.sum()),'churn_rate_pct':round(float(s.churned.mean()*100),2),'status_counts':r.status.value_counts().to_dict(),'successful_recharge_total':int(r.loc[r.status=='success','amount_inr'].sum()),'queries':q})
    (ROOT/'outputs/part_a_audit.json').write_text(json.dumps(audit,indent=2,default=str))
    return audit
if __name__=='__main__': print(json.dumps(run(),indent=2,default=str))
