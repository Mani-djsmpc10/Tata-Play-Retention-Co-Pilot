"""Smoke tests for required repository artifacts and output contracts."""
from pathlib import Path
import json,pandas as pd
ROOT=Path(__file__).resolve().parents[1]

def test_required_files_exist():
    """Check all required source and generated artifact paths."""
    for p in ['generate_data.py','mock_llm.py','requirements.txt','.gitignore','README.md','sql/queries.sql','llm_client.py','copilot.py','data/tataplay.db','data/clean/subscribers.csv','data/clean/recharges.csv','data/clean/plans.csv','outputs/churn_model.joblib','outputs/test_scores.csv','outputs/segments.csv','outputs/retention_priority.csv','outputs/ticket_classification.csv','outputs/ticket_extractions.jsonl','outputs/rag_eval.csv','outputs/retention_briefs.jsonl']:
        assert (ROOT/p).exists(),p

def test_output_row_counts():
    """Check the key row counts expected by the capstone brief."""
    assert len(pd.read_csv(ROOT/'data/clean/subscribers.csv'))==2400
    assert len(pd.read_csv(ROOT/'outputs/test_scores.csv'))==480
    assert len(pd.read_csv(ROOT/'outputs/segments.csv'))==2400
    assert len(pd.read_csv(ROOT/'outputs/retention_priority.csv'))==15
    assert len(pd.read_csv(ROOT/'outputs/ticket_classification.csv'))==146
    assert len((ROOT/'outputs/ticket_extractions.jsonl').read_text().splitlines())==150
    assert len((ROOT/'outputs/retention_briefs.jsonl').read_text().splitlines())==15

def test_reported_acceptance_bars():
    """Check the selected churn model and ticket/brief completion counts."""
    b=json.loads((ROOT/'outputs/part_b_report.json').read_text())
    assert b['test']['cost_inr']<=74160 and b['test']['recall']>=.55 and b['test']['f1']>=.50
    d=json.loads((ROOT/'outputs/part_d_report.json').read_text())
    assert d['extraction']['valid_first_attempt']==118
    assert d['extraction']['valid_after_retry']==28
    assert d['extraction']['manual_review']==4
    assert d['retention_briefs']['valid']==15
