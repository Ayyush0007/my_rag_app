# ask.py (Phase 2 - Hybrid Search + Reranker + Versioned Prompts)
import os, json
import yaml
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder
from typing import List

load_dotenv()

# ── EXPERIMENT SETTINGS ───────────────────────────────────────────────────
# Experiment 1: Adjust Hybrid Search Weights
# [0.5, 0.5] = equal BM25 and vector (default)
# [0.3, 0.7] = trust vector more (conceptual questions)
# [0.7, 0.3] = trust keyword more (specific term lookups)
WEIGHTS = [0.3, 0.7]

# Experiment 2: Change the Number of Retrieved Chunks
# Higher precision (slower): BM25_K=5, VECTOR_K=5, RERANK_TOP_N=3
# Default (balanced):        BM25_K=3, VECTOR_K=3, RERANK_TOP_N=3
# Faster (less precise):     BM25_K=2, VECTOR_K=2, RERANK_TOP_N=3
BM25_K = 3       # chunks from BM25
VECTOR_K = 3     # chunks from vector search
RERANK_TOP_N = 3 # final chunks after reranking

# ── 1. LOAD VERSIONED PROMPT FROM YAML ──────────────────────────────────
print('Loading prompt config...')
with open('prompts.yaml', 'r') as f:
    config = yaml.safe_load(f)
prompt_config = config['rag_prompt']
print(f"  Using prompt version: {prompt_config['version']}")

# ── 2. LOAD VECTOR STORE ─────────────────────────────────────────────────
print('Loading FAISS...')
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
db = FAISS.load_local("faiss_db", embeddings, allow_dangerous_deserialization=True)
vector_retriever = db.as_retriever(search_kwargs={'k': VECTOR_K})

# ── 3. LOAD BM25 RETRIEVER ───────────────────────────────────────────────
print('Loading BM25 keyword retriever...')
with open('chunks.json', 'r') as f:
    chunks_data = json.load(f)
docs_for_bm25 = [
    Document(page_content=c['text'], metadata={'source': c['source'], 'page': c['page']})
    for c in chunks_data
]
bm25_retriever = BM25Retriever.from_documents(docs_for_bm25)
bm25_retriever.k = BM25_K

# ── 4. HYBRID RETRIEVER ──────────────────────────────────────────────────
class HybridRetriever(BaseRetriever):
    bm25: BM25Retriever
    vector: object
    weights: list = WEIGHTS

    class Config:
        arbitrary_types_allowed = True

    def _get_relevant_documents(self, query: str, *, run_manager=None) -> List[Document]:
        bm25_docs = self.bm25.invoke(query)
        vector_docs = self.vector.invoke(query)

        scored = {}
        for rank, doc in enumerate(bm25_docs):
            key = doc.page_content
            scored[key] = scored.get(key, 0) + self.weights[0] * (1 / (rank + 1))
        for rank, doc in enumerate(vector_docs):
            key = doc.page_content
            scored[key] = scored.get(key, 0) + self.weights[1] * (1 / (rank + 1))

        all_docs = {doc.page_content: doc for doc in bm25_docs + vector_docs}
        sorted_keys = sorted(scored.keys(), key=lambda k: scored[k], reverse=True)
        return [all_docs[k] for k in sorted_keys]

hybrid_retriever = HybridRetriever(bm25=bm25_retriever, vector=vector_retriever, weights=WEIGHTS)

# ── 5. LOAD CROSS-ENCODER RERANKER ───────────────────────────────────────
print('Loading reranker model (first run downloads ~90MB)...')
reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

# ── 6. LLM SETUP (Groq - free and fast) ──────────────────────────────────
llm = ChatGroq(
    model='llama-3.3-70b-versatile',
    temperature=0,
    api_key=os.environ.get('GROQ_API_KEY')
)

# ── 7. CITATION ENFORCEMENT FUNCTION ─────────────────────────────────────
def enforce_citation(answer: str, sources: str) -> tuple:
    if 'ANSWER_NOT_FOUND' in answer or not sources.strip():
        return 'I could not find an answer to this question in your documents.', False
    return answer, True

# ── 8. RERANKING FUNCTION ─────────────────────────────────────────────────
def rerank_docs(question: str, docs: list, top_n: int = RERANK_TOP_N) -> list:
    if not docs:
        return docs
    pairs = [[question, doc.page_content] for doc in docs]
    scores = reranker.predict(pairs)
    scored = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
    return [doc for _, doc in scored[:top_n]]

# ── 9. MAIN QUERY FUNCTION ────────────────────────────────────────────────
def ask(question: str) -> dict:
    raw_docs = hybrid_retriever.invoke(question)
    reranked_docs = rerank_docs(question, raw_docs, top_n=RERANK_TOP_N)
    context = '\n\n'.join(
        f'[Source: {d.metadata.get("source", "unknown")}, Page {d.metadata.get("page", "?")}]\n{d.page_content}'
        for d in reranked_docs
    )
    sources = ', '.join(set(
        f"{d.metadata.get('source', 'unknown')} p.{d.metadata.get('page', '?')}"
        for d in reranked_docs
    ))
    filled_prompt = prompt_config['template'].format(summaries=context, question=question)
    response = llm.invoke(filled_prompt)
    raw_answer = response.content
    final_answer, found = enforce_citation(raw_answer, sources)
    return {
        'answer': final_answer,
        'sources': sources if found else 'N/A',
        'found': found,
        'chunks_used': len(reranked_docs)
    }

# ── 10. INTERACTIVE LOOP ──────────────────────────────────────────────────
print(f'\nPhase 2 RAG ready!')
print(f'  Weights : BM25={WEIGHTS[0]}, vector={WEIGHTS[1]}')
print(f'  Chunks  : BM25={BM25_K} + vector={VECTOR_K} = {BM25_K+VECTOR_K} total → rerank to top {RERANK_TOP_N}')
print('Type quit to exit.\n')

while True:
    question = input('Your question: ')
    if question.lower() == 'quit':
        break
    result = ask(question)
    print('\n--- ANSWER ---')
    print(result['answer'])
    if result['found']:
        print('\n--- SOURCES ---')
        print(result['sources'])
        print(f"--- ({result['chunks_used']} chunks used after reranking) ---")
    print('-' * 50 + '\n')