"""Build validated retention briefs using SQLite, the saved churn pipeline and retrieved policy context."""
from pathlib import Path
import sys,json,sqlite3
from typing import Literal
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pandas as pd
from pydantic import BaseModel,ValidationError
import mock_llm
from llm_client import call_llm
from rag import PolicyRetriever
from features import build_features,FEATURES
from joblib import load
ROOT=Path(__file__).resolve().parent
_CACHE={}
class RetentionBrief(BaseModel):
    """Validated response schema for a subscriber retention brief."""
    subscriber_id:str
    risk_band:Literal['High','Medium','Low']
    recommended_action:str
    policy_source:str

def build_brief(subscriber_id,priority_row=None,retriever=None):
    """Build and validate one retention brief for a priority subscriber."""
    if retriever is None: retriever=PolicyRetriever()
    pr=pd.read_csv(ROOT/'outputs/retention_priority.csv')
    row=pr[pr.subscriber_id==subscriber_id].iloc[0] if priority_row is None else priority_row
    if not _CACHE:
        con0=sqlite3.connect(ROOT/'data/tataplay.db')
        all_s0=pd.read_sql_query('SELECT * FROM subscribers',con0); all_r0=pd.read_sql_query('SELECT * FROM recharges',con0); con0.close()
        _CACHE['features']=build_features(all_s0,all_r0)
        _CACHE['model']=load(ROOT/'outputs/churn_model.joblib')
        _CACHE['segments']=pd.read_csv(ROOT/'outputs/segments.csv').set_index('subscriber_id').segment_name.to_dict()
    con=sqlite3.connect(ROOT/'data/tataplay.db')
    base=pd.read_sql_query('SELECT * FROM subscribers WHERE subscriber_id=?',con,params=(subscriber_id,))
    tenure=int(base.iloc[0].tenure_months)
    nf=int(pd.read_sql_query("SELECT COUNT(*) n FROM recharges WHERE subscriber_id=? AND status='failed' AND recharge_date BETWEEN '2025-10-01' AND '2026-03-31'",con,params=(subscriber_id,)).iloc[0,0])
    con.close()
    d=_CACHE['features']; feat=d[d.subscriber_id==subscriber_id][FEATURES].replace({None:float('nan')})
    model=_CACHE['model']; rescored=float(model.predict_proba(feat)[:,1][0]); prob=float(row.churn_probability)
    assert round(rescored,4)==round(prob,4),f'Probability mismatch for {subscriber_id}: {rescored} vs {prob}'
    band='High' if prob>=.40 else ('Medium' if prob>=.20 else 'Low')
    segment=str(_CACHE['segments'][subscriber_id])
    query=f'retention offer for a {band} risk subscriber with {tenure} months tenure and {nf} failed recharges'
    chunks=retriever.retrieve(query,3)
    context='\n\n'.join(f"[{x['source']}]\n{x['text']}" for x in chunks)
    user=f'FACTS:\nsubscriber_id: {subscriber_id}\nrisk_band: {band}\ntenure_months: {tenure}\nfailed_recharges_6m: {nf}\nsegment: {segment}\n\nPOLICY CONTEXT:\n{context}'
    system='RETENTION BRIEF. Reply with one JSON object only. Use only the policy context; do not invent an offer. Return subscriber_id, risk_band, recommended_action and policy_source.'
    raw=call_llm([{'role':'system','content':system},{'role':'user','content':user}])
    for attempt in range(3):
        try:
            obj=RetentionBrief.model_validate_json(raw)
            if obj.subscriber_id!=subscriber_id or obj.risk_band!=band: raise ValueError('subscriber_id or risk_band mismatch')
            if obj.policy_source not in {p.name for p in (ROOT/'data/policies').glob('*.txt')}: raise ValueError('unknown policy_source')
            return {'subscriber_id':subscriber_id,'risk_band':band,'tenure_months':tenure,'failed_recharges_6m':nf,'segment':segment,'churn_probability':prob,'rescored_probability':rescored,'brief':obj.model_dump()}
        except Exception as e:
            if attempt==2: raise
            raw=call_llm([{'role':'system','content':system},{'role':'user','content':user},{'role':'assistant','content':raw},{'role':'user','content':f'VALIDATION ERROR: {e}. Return one corrected JSON object only.'}])

def run():
    """Generate JSONL retention briefs for all 15 priority subscribers."""
    retriever=PolicyRetriever(); pr=pd.read_csv(ROOT/'outputs/retention_priority.csv'); rows=[]
    for _,r in pr.iterrows(): rows.append(build_brief(r.subscriber_id,r,retriever))
    (ROOT/'outputs/retention_briefs.jsonl').write_text('\n'.join(json.dumps(x) for x in rows)+'\n')
    return rows
if __name__=='__main__': print(json.dumps(run(),indent=2))
