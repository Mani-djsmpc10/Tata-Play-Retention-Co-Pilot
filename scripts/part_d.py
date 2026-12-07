"""Ticket classification, validated extraction, grounded policy QA and retention copilot evaluation."""
from pathlib import Path
import sys,json,re,csv
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
from pydantic import BaseModel,Field,ValidationError
from typing import Literal,Optional
import mock_llm
from llm_client import call_llm
from rag import PolicyRetriever,chunk_text
import copilot
ROOT=Path(__file__).resolve().parents[1]
class TicketRecord(BaseModel):
    """Validated structured fields extracted from one customer ticket."""
    subscriber_id:Optional[str]=None
    category:Literal['billing','signal','plan_change','cancellation','other']
    urgency:int=Field(ge=1,le=5)
    wants_refund:bool

def _messages(system,user):
    """Build system and user message dictionaries for the offline mock."""
    return [{'role':'system','content':system},{'role':'user','content':user}]

def classifier_run(tickets,examples,mode):
    """Run one classifier prompt configuration over readable tickets."""
    if mode=='weak': system='TICKET CLASSIFIER. Classify the ticket.'
    else:
        system=('TICKET CLASSIFIER. You are a support ticket classifier. Classify the customer ticket into exactly one of these four labels: billing, signal, plan_change, cancellation. Respond with only the label. Do not create new labels.')
        if mode=='few_shot':
            system+='\nExamples:\n'+'\n'.join(f'Ticket: {r.text}\nLabel: {r.label}' for r in examples.itertuples())
    outs=[]; correct=0; valid=0; mock_llm.reset(); before=__import__('llm_client').RATE_LIMIT_RECOVERIES
    chain=None
    try:
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.output_parsers import StrOutputParser
        prompt=ChatPromptTemplate.from_messages([('system','{system_prompt}'),('human','{ticket_text}')])
        def model_function(prompt_value):
            """Convert LangChain messages to the mock API and return generated text."""
            converted=[{'role':('assistant' if m.type=='ai' else ('user' if m.type=='human' else 'system')),'content':m.content} for m in prompt_value.to_messages()]
            return call_llm(converted)
        chain=prompt | model_function | StrOutputParser()
    except ImportError:
        chain=None
    for r in tickets.itertuples():
        ans=(chain.invoke({'system_prompt':system,'ticket_text':r.text}) if chain is not None else call_llm(_messages(system,r.text))).strip()
        outs.append(ans)
        if ans in ['billing','signal','plan_change','cancellation']: valid+=1; correct+=int(ans==r.true_category)
    rec=__import__('llm_client').RATE_LIMIT_RECOVERIES-before
    return outs,{'valid_labels':valid,'correct':correct,'accuracy_pct':round(correct/len(tickets)*100,2),'rate_limits_recovered':rec}

def extraction_run(tickets):
    """Extract all ticket records, retry schema failures twice and preserve manual-review rows."""
    mock_llm.reset(); outputs=[]; fail_kinds={}; firstfails=0; first_failure_detail={'chatty_invalid_json':0,'unreadable_ticket':0,'urgency_out_of_range':0,'invalid_category':0}; before=__import__('llm_client').RATE_LIMIT_RECOVERIES
    try:
        from langchain_core.output_parsers import PydanticOutputParser
        parser=PydanticOutputParser(pydantic_object=TicketRecord); format_instructions=parser.get_format_instructions()
    except ImportError:
        parser=None; format_instructions=str(TicketRecord.model_json_schema())
    system='TICKET EXTRACTOR. Extract fields and return JSON only. Required format: '+format_instructions
    extract_chain=None
    if parser is not None:
        try:
            from langchain_core.prompts import ChatPromptTemplate
            prompt=ChatPromptTemplate.from_messages([('system','TICKET EXTRACTOR. Extract the ticket as the requested structured object. {format_instructions}'),('human','{ticket_text}')]).partial(format_instructions=format_instructions)
            def extraction_model(prompt_value):
                """Send LangChain's formatted messages to the offline mock."""
                converted=[{'role':('assistant' if m.type=='ai' else ('user' if m.type=='human' else 'system')),'content':m.content} for m in prompt_value.to_messages()]
                return call_llm(converted)
            extract_chain=prompt | extraction_model | parser
        except ImportError:
            extract_chain=None
    def parse_record(text):
        """Parse one model reply using the LangChain Pydantic parser or Pydantic directly."""
        return parser.parse(text) if parser is not None else TicketRecord.model_validate_json(text)
    for r in tickets.itertuples():
        messages=_messages(system,r.text); status='valid'; rec=None; attempts=1; raw=''
        try:
            if extract_chain is not None:
                rec=extract_chain.invoke({'ticket_text':r.text}); raw=rec.model_dump_json()
            else:
                raw=call_llm(messages); rec=parse_record(raw)
        except Exception as e:
            raw=getattr(e,'llm_output',raw)
            firstfails+=1
            try:
                parsed=__import__('json').loads(raw); kind='schema_validation'
                if parsed.get('urgency')==7: first_failure_detail['urgency_out_of_range']+=1
                if parsed.get('category') not in ['billing','signal','plan_change','cancellation','other']: first_failure_detail['invalid_category']+=1
            except Exception:
                kind='invalid_json'
                if r.text.strip()=='...': first_failure_detail['unreadable_ticket']+=1
                else: first_failure_detail['chatty_invalid_json']+=1
            fail_kinds[kind]=fail_kinds.get(kind,0)+1
            status='manual_review'
            for retry in range(2):
                attempts+=1; messages.extend([{'role':'assistant','content':raw},{'role':'user','content':f'VALIDATION ERROR: {e}'}])
                try:
                    raw=call_llm(messages); rec=parse_record(raw); status='valid'; break
                except Exception as e2: e=e2
        outputs.append({'ticket_id':r.ticket_id,'status':status,'attempts':attempts,'record':rec.model_dump() if rec else None})
    (ROOT/'outputs/ticket_extractions.jsonl').write_text('\n'.join(json.dumps(x) for x in outputs)+'\n')
    validrows=[x['record'] for x in outputs if x['record']]
    return outputs,{'valid_first_attempt':len(outputs)-firstfails,'valid_after_retry':sum(x['status']=='valid' and x['attempts']>1 for x in outputs),'manual_review':sum(x['status']=='manual_review' for x in outputs),'first_attempt_failures':firstfails,'first_failure_kinds':fail_kinds,'first_failure_detail':first_failure_detail,'rate_limits_recovered':__import__('llm_client').RATE_LIMIT_RECOVERIES-before,'valid_records_wants_refund_true':sum(x['wants_refund'] for x in validrows),'valid_records_null_subscriber_id':sum(x['subscriber_id'] is None for x in validrows)}

def rag_run():
    """Evaluate policy retrieval, grounded and ungrounded answers, and alternate chunk size."""
    retr=PolicyRetriever(400,60); ev=pd.read_csv(ROOT/'data/raw/policy_eval.csv'); files=sorted((ROOT/'data/policies').glob('*.txt'))
    stop=mock_llm.STOP; rows=[]; top1ans=[]; top1un=[]; baseline=0; grounded_hits=0; ungrounded_unique=set()
    mock_llm.reset()
    for r in ev.itertuples():
        hits=retr.retrieve(r.question,3); top=hits[0]; expected=r.expected_file if isinstance(r.expected_file,str) else ''
        if expected:
            top1ans.append(top['similarity']); baseline_tokens=set(re.findall(r'[a-z]+',r.question.lower()))-stop
            ranks=[]
            for f in files:
                toks=set(re.findall(r'[a-z]+',f.read_text().lower()))-stop; ranks.append((len(toks&baseline_tokens),f.name))
            chosen=sorted(ranks,key=lambda x:(-x[0],x[1]))[0][1]; baseline+=int(chosen==expected)
        else: top1un.append(top['similarity'])
        context='\n\n'.join(f"[{x['source']}]\n{x['text']}" for x in hits)
        if top['similarity']>=.32:
            sysmsg='POLICY ASSISTANT. Answer using only the context below. Say you do not have enough information otherwise.'
            user=f'CONTEXT:\n{context}\n\nQUESTION:\n{r.question}'
            grounded=call_llm(_messages(sysmsg,user))
        else: grounded="I don't have enough information to answer that."
        ungrounded=call_llm(_messages('POLICY ASSISTANT. Answer the question.',r.question)); ungrounded_unique.add(ungrounded)
        fact=str(r.expected_fact) if isinstance(r.expected_fact,str) else ''; fact_ok=bool(fact and fact.lower() in grounded.lower())
        grounded_hits+=int(fact_ok)
        rows.append({'question':r.question,'expected_file':expected,'top1_source':top['source'],'top1_similarity':top['similarity'],'hit_at_3':bool(expected and any(x['source']==expected for x in hits)),'grounded_answer':grounded,'ungrounded_answer':ungrounded})
    pd.DataFrame(rows).to_csv(ROOT/'outputs/rag_eval.csv',index=False)
    small=PolicyRetriever(200,30); small_chunks=len(small.docs); small_top3=0; small_answers=0
    for r in ev[ev.expected_file.fillna('')!=''].itertuples():
        h=small.retrieve(r.question,3); has=any(r.expected_fact.lower() in x['text'].lower() for x in h); small_top3+=int(has)
        ctx='\n\n'.join(f"[{x['source']}]\n{x['text']}" for x in h)
        ans=call_llm(_messages('POLICY ASSISTANT. Answer using only the context below.',f'CONTEXT:\n{ctx}\n\nQUESTION:\n{r.question}'))
        small_answers+=int(str(r.expected_fact).lower() in ans.lower())
    answer_sims=[x['top1_similarity'] for x in rows if x['expected_file']]; un_sims=[x['top1_similarity'] for x in rows if not x['expected_file']]
    threshold=(min(answer_sims)+max(un_sims))/2 if answer_sims and un_sims else .3
    return {'backend':retr.backend,'chunk_count':len(retr.docs),'chunks_by_file':{p.name:sum(m['source']==p.name for m in retr.meta) for p in files},'top3_hits':sum(x['hit_at_3'] for x in rows if x['expected_file']),'top1_hits':sum(x['top1_source']==x['expected_file'] for x in rows if x['expected_file']),'answerable_similarity_min':min(answer_sims),'answerable_similarity_max':max(answer_sims),'answerable_similarity_mean':sum(answer_sims)/len(answer_sims),'unanswerable_similarities':un_sims,'keyword_baseline_correct':baseline,'grounded_expected_facts':grounded_hits,'unanswerable_fallbacks':sum(x['grounded_answer']=="I don't have enough information to answer that." for x in rows if not x['expected_file']),'ungrounded_distinct_answers':len(ungrounded_unique),'rejection_threshold':threshold,'small_chunks':{'count':small_chunks,'facts_in_top3':small_top3,'grounded_expected_facts':small_answers}}

def run():
    """Run Part D outputs and report metrics."""
    out=ROOT/'outputs'; out.mkdir(exist_ok=True)
    tickets=pd.read_csv(ROOT/'data/raw/tickets.csv'); readable=tickets[tickets.text!='...'].copy(); examples=pd.read_csv(ROOT/'data/raw/few_shot_examples.csv')
    class_results={}; allouts={}
    for mode in ['weak','zero_shot','few_shot']:
        allouts[mode],class_results[mode]=classifier_run(readable,examples,mode)
    pd.DataFrame({'ticket_id':readable.ticket_id,'true_category':readable.true_category,'zero_shot':allouts['zero_shot'],'few_shot':allouts['few_shot']}).to_csv(out/'ticket_classification.csv',index=False)
    wrong=pd.DataFrame({'ticket_id':readable.ticket_id,'text':readable.text,'true_category':readable.true_category,'few_shot':allouts['few_shot']}); wrong=wrong[wrong.true_category!=wrong.few_shot]
    ext,ext_metrics=extraction_run(tickets)
    rag=rag_run()
    briefs=copilot.run()
    from collections import Counter
    risk=Counter(x['risk_band'] for x in briefs); actions=Counter(x['brief']['recommended_action'] for x in briefs)
    report={'classifier':class_results,'few_shot_errors':wrong[['ticket_id','text','true_category','few_shot']].to_dict('records'),'extraction':ext_metrics,'rag':rag,'retention_briefs':{'valid':len(briefs),'risk_bands':dict(risk),'actions':dict(actions)}}
    (out/'part_d_report.json').write_text(json.dumps(report,indent=2,default=float)); return report
if __name__=='__main__': print(json.dumps(run(),indent=2,default=float))
