"""Run the required offline LLM client demonstrations and save their observations."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import mock_llm
from llm_client import call_llm
ROOT=Path(__file__).resolve().parents[1]

def run():
    """Demonstrate auth errors, wrong URL, truncation, statelessness and 429 recovery."""
    mock_llm.reset(); noauth=mock_llm.post(mock_llm.URL,headers={},json={'model':'m','messages':[{'role':'user','content':'Hi'}]}).status_code
    mock_llm.reset(); wrong=mock_llm.post('https://wrong.invalid',headers={'Authorization':'Bearer x'},json={'model':'m','messages':[{'role':'user','content':'Hi'}]}).status_code
    mock_llm.reset(); length=mock_llm.post(mock_llm.URL,headers={'Authorization':'Bearer x'},json={'model':'m','messages':[{'role':'system','content':'TICKET CLASSIFIER. Classify.'},{'role':'user','content':'This is a refund and payment issue.'}],'max_tokens':3}).json()['choices'][0]['finish_reason']
    mock_llm.reset(); alone=call_llm([{'role':'user','content':'What is my name?'}])
    mock_llm.reset(); memory=call_llm([{'role':'user','content':'My name is Asha.'},{'role':'assistant','content':'Nice to meet you.'},{'role':'user','content':'What is my name?'}])
    mock_llm.reset(); before=mock_llm._state['calls']; recovered_before=__import__('llm_client').RATE_LIMIT_RECOVERIES
    for i in range(30): call_llm([{'role':'user','content':f'Hello {i}'}])
    result={'missing_auth_status':noauth,'wrong_url_status':wrong,'finish_reason_max_tokens_3':length,'stateless_alone':alone,'stateless_with_history':memory,'simple_calls':30,'total_post_calls':mock_llm._state['calls']-before,'rate_limits_recovered':__import__('llm_client').RATE_LIMIT_RECOVERIES-recovered_before}
    (ROOT/'outputs/llm_demos.json').write_text(json.dumps(result,indent=2)); return result
if __name__=='__main__': print(json.dumps(run(),indent=2))
