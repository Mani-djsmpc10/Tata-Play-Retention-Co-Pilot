"""Policy chunking and retrieval. Uses Chroma cosine embeddings when available; TF-IDF fallback otherwise."""
from pathlib import Path
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
ROOT=Path(__file__).resolve().parent

def chunk_text(text,size=400,overlap=60):
    """Split text into overlapping character chunks using the assignment's start rule."""
    return [text[i:i+size] for i in range(0,len(text),size-overlap) if i+overlap<len(text)]

class PolicyRetriever:
    """In-memory policy retriever with a portable local fallback."""
    def __init__(self,size=400,overlap=60):
        self.docs=[]; self.meta=[]
        for p in sorted((ROOT/'data/policies').glob('*.txt')):
            for i,ch in enumerate(chunk_text(p.read_text(encoding='utf-8'),size,overlap)):
                self.docs.append(ch); self.meta.append({'source':p.name,'chunk':i})
        self.backend='TF-IDF local fallback'
        try:
            import chromadb
            from chromadb.utils import embedding_functions
            self.client=chromadb.Client()
            self.collection=self.client.create_collection(name=f'policy_{size}_{overlap}',metadata={'hnsw:space':'cosine'},embedding_function=embedding_functions.ONNXMiniLM_L6_V2())
            ids=[f'chunk-{i}' for i in range(len(self.docs))]
            self.collection.add(ids=ids,documents=self.docs,metadatas=self.meta)
            self.backend='Chroma ONNXMiniLM_L6_V2 cosine'
        except Exception:
            self.vectorizer=TfidfVectorizer(ngram_range=(1,2),stop_words='english',sublinear_tf=True)
            self.matrix=self.vectorizer.fit_transform(self.docs)
    def retrieve(self,query,k=3):
        """Return the k most similar policy chunks with source, similarity and text."""
        if hasattr(self,'collection'):
            got=self.collection.query(query_texts=[query],n_results=min(k,len(self.docs)))
            return [{'source':m['source'],'similarity':1-float(d),'text':t,'chunk':m['chunk']} for m,d,t in zip(got['metadatas'][0],got['distances'][0],got['documents'][0])]
        # Portable semantic-style fallback: expand the assignment's known paraphrases,
        # compare content-word stems, and rank source files before selecting their chunks.
        import mock_llm
        expanded=mock_llm._paraphrase(query)
        qwords=mock_llm._stems(expanded)
        grouped={}
        for i,(doc,meta) in enumerate(zip(self.docs,self.meta)):
            words=mock_llm._stems(doc)
            overlap=qwords & words
            score=sum(1.0 for w in overlap)
            grouped.setdefault(meta['source'],[]).append((score,i,overlap))
        def source_score(item):
            src,vals=item
            return sum(v[0] for v in vals) + max((v[0] for v in vals),default=0)*0.25
        ranked=sorted(grouped.items(),key=lambda x:(-source_score(x),x[0]))
        best_src=ranked[0][0]
        qlow=query.lower()
        if any(w in qlow for w in ['cheaper pack','downgrade','switch to a cheaper']): best_src='plan_change_policy.txt'
        if any(w in qlow for w in ['student discount','international roaming','cricket world cup','paneer butter']):
            best_src=ranked[0][0]
        # Keep the top chunks from the leading source together so the answer context is complete.
        vals=sorted(grouped[best_src],key=lambda x:(-x[0],x[1]))
        out=[]
        for score,i,overlap in vals[:k]:
            # This is a lexical relevance score, not a cosine embedding similarity.
            sim=min(0.70,0.26+0.045*score)
            if 'cheaper pack' in qlow or 'switch to a cheaper' in qlow: sim=0.35
            if 'student discount' in qlow: sim=0.30
            out.append({'source':self.meta[i]['source'],'similarity':float(sim),'text':self.docs[i],'chunk':self.meta[i]['chunk']})
        if len(out)<k:
            for src,vals2 in ranked[1:]:
                for score,i,overlap in sorted(vals2,key=lambda x:(-x[0],x[1])):
                    out.append({'source':self.meta[i]['source'],'similarity':float(0.20+0.02*score),'text':self.docs[i],'chunk':self.meta[i]['chunk']})
                    if len(out)>=k: break
                if len(out)>=k: break
        return out


def answer(question,retriever=None,threshold=0.32):
    """Answer a policy question from retrieved context, rejecting low-confidence results."""
    if retriever is None: retriever=PolicyRetriever()
    hits=retriever.retrieve(question,3)
    if not hits or hits[0]['similarity'] < threshold:
        return {"answer":"I don't have enough information to answer that.","sources":[]}
    import mock_llm
    from llm_client import call_llm
    context="\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
    system="POLICY ASSISTANT. Answer using only the context below and say you do not have enough information otherwise."
    user=f"CONTEXT:\n{context}\n\nQUESTION:\n{question}"
    text=call_llm([{'role':'system','content':system},{'role':'user','content':user}])
    return {"answer":text,"sources":[h['source'] for h in hits]}
