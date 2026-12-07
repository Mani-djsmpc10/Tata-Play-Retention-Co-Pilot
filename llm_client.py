"""Reliable client wrapper for the supplied offline mock chat-completion API."""
import os,time,warnings
import mock_llm
BASE_DELAY=0.05
RATE_LIMIT_RECOVERIES=0

def call_llm(messages,temperature=0.0,max_tokens=300):
    """Call the offline mock (or configured live endpoint), retrying HTTP 429 up to three times."""
    payload={'model':'openai/gpt-4o-mini','messages':messages,'temperature':temperature,'max_tokens':max_tokens}
    live=os.getenv('LLM_MODE','').lower()=='live'
    if live:
        import requests
        url=os.getenv('LLM_URL','https://openrouter.ai/api/v1/chat/completions')
        key=os.getenv('LLM_API_KEY','')
        post=lambda: requests.post(url,headers={'Authorization':f'Bearer {key}','Content-Type':'application/json'},json=payload,timeout=60)
    else:
        url=mock_llm.URL; key='offline-mock-token'
        post=lambda: mock_llm.post(url,headers={'Authorization':f'Bearer {key}','Content-Type':'application/json'},json=payload)
    global RATE_LIMIT_RECOVERIES
    for n in range(4):
        resp=post()
        if resp.status_code==429:
            RATE_LIMIT_RECOVERIES += 1
            if n>=3: raise RuntimeError('LLM rate limit persisted after 3 retries')
            time.sleep(BASE_DELAY*(2**n)); continue
        if resp.status_code!=200: raise RuntimeError(f'LLM request failed with HTTP {resp.status_code}: {resp.text}')
        body=resp.json(); choice=body['choices'][0]
        if choice.get('finish_reason')=='length':
            warnings.warn('LLM response reached max_tokens (finish_reason=length); returned content may be truncated.', RuntimeWarning)
            return choice['message']['content']
        return choice['message']['content']
    raise RuntimeError('LLM request failed')
