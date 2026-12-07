"""Shared feature construction for churn training and retention-brief rescoring."""
import pandas as pd
from pathlib import Path
SNAP=pd.Timestamp('2026-03-31')
NUMERIC=['tenure_months','age','add_on_count','monthly_recharge_inr','hours_watched_per_week','hd_hours_per_week','sports_hours_per_week','channels_watched','support_calls_90d','n_success_6m','n_failed_6m','recency_days']
CATEGORICAL=['city','plan_id','payment_mode','auto_renew']
FEATURES=NUMERIC+CATEGORICAL

def build_features(subscribers,recharges):
    """Return subscriber rows joined with six-month successful/failed counts and recency."""
    s=subscribers.copy(); r=recharges.copy(); r['recharge_date']=pd.to_datetime(r.recharge_date)
    r=r[r.recharge_date<=SNAP]
    r['is_success']=r.status.eq('success'); r['is_failed']=r.status.eq('failed')
    agg=r.groupby('subscriber_id').agg(n_success_6m=('is_success','sum'),n_failed_6m=('is_failed','sum'),last_success=('recharge_date',lambda x:x[r.loc[x.index,'status'].eq('success')].max() if r.loc[x.index,'status'].eq('success').any() else pd.NaT))
    out=s.merge(agg,left_on='subscriber_id',right_index=True,how='left')
    out[['n_success_6m','n_failed_6m']]=out[['n_success_6m','n_failed_6m']].fillna(0)
    out['recency_days']=(SNAP-out.last_success).dt.days
    return out
