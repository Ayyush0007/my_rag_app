# evaluate.py  -  Phase 3 Evaluation Pipeline
import os, json, sys
from dotenv import load_dotenv
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder
from typing import List
import yaml
import numpy as np

load_dotenv()

# ── THRESHOLDS ────────────────────────────────────────────────────
FAITHFULNESS_THRESHOLD = 0.75
RELEVANCY_THRESHOLD    = 0.75

# ── RAGAS METRICS via Groq ────────────────────────────────────────
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
llm        = ChatGroq(
    model='llama-3.3-70b-versatile',
    temperature=0,
    api_key=os.environ.get('GROQ_API_KEY'),
    n=1  # Groq only supports n=1
)

ragas_llm        = LangchainLLMWrapper(llm)
ragas_embeddings = LangchainEmbeddingsWrapper(embeddings)

faithfulness.llm        = ragas_llm
answer_relevancy.llm        = ragas_llm
answer_relevancy.embeddings = ragas_embeddings

# ── LOAD RAG SYSTEM ───────────────────────────────────────────────
print('Loading RAG system...')
with open('prompts.yaml', 'r') as f:
    config = yaml.safe_load(f)
prompt_template = config['rag_prompt']['template']

db       = FAISS.load_local("faiss_db", embeddings, allow_dangerous_deserialization=True)
reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

# ── BM25 + HYBRID RETRIEVER ───────────────────────────────────────
with open('chunks.json', 'r') as f:
    chunks_data = json.load(f)
docs_for_bm25 = [Document(page_content=c['text'], metadata={'source': c['source']}) for c in chunks_data]
bm25_retriever   = BM25Retriever.from_documents(docs_for_bm25)
bm25_retriever.k = 3
vector_retriever = db.as_retriever(search_kwargs={'k': 3})

class HybridRetriever(BaseRetriever):
    bm25: BM25Retriever
    vector: object

    class Config:
        arbitrary_types_allowed = True

    def _get_relevant_documents(self, query: str, *, run_manager=None) -> List[Document]:
        bm25_docs   = self.bm25.invoke(query)
        vector_docs = self.vector.invoke(query)
        seen, combined = set(), []
        for doc in bm25_docs + vector_docs:
            if doc.page_content not in seen:
                seen.add(doc.page_content)
                combined.append(doc)
        return combined

hybrid_retriever = HybridRetriever(bm25=bm25_retriever, vector=vector_retriever)

def get_answer_and_contexts(question: str):
    raw_docs = hybrid_retriever.invoke(question)
    pairs    = [[question, d.page_content] for d in raw_docs]
    scores   = reranker.predict(pairs)
    reranked = [d for _, d in sorted(zip(scores, raw_docs), key=lambda x: x[0], reverse=True)[:3]]
    context       = '\n\n'.join(d.page_content for d in reranked)
    contexts_list = [d.page_content for d in reranked]
    filled        = prompt_template.format(summaries=context, question=question)
    response      = llm.invoke(filled)
    return response.content, contexts_list

# ── LOAD GOLDEN DATASET ───────────────────────────────────────────
print('Loading golden dataset...')
with open('golden_dataset.json', 'r') as f:
    golden = json.load(f)

eval_rows = [row for row in golden if row['ground_truth'] != 'NOT_IN_DOCUMENT']
print(f'  Evaluating {len(eval_rows)} questions (skipping trick questions)')

# ── RUN RAG ON EVERY QUESTION ─────────────────────────────────────
print('Running RAG pipeline on all questions...')
questions, answers, contexts, ground_truths = [], [], [], []

for i, row in enumerate(eval_rows):
    print(f'  Question {i+1}/{len(eval_rows)}: {row["question"][:50]}...')
    answer, ctx = get_answer_and_contexts(row['question'])
    questions.append(row['question'])
    answers.append(answer)
    contexts.append(ctx)
    ground_truths.append(row['ground_truth'])

# ── EVALUATE WITH RAGAS ───────────────────────────────────────────
print('\nScoring with RAGAS...')
eval_dataset = Dataset.from_dict({
    'question':     questions,
    'answer':       answers,
    'contexts':     contexts,
    'ground_truth': ground_truths,
})

results = evaluate(
    eval_dataset,
    metrics=[faithfulness, answer_relevancy]
)

# Results may be list or float - handle both
def safe_score(val):
    if isinstance(val, list):
        valid = [v for v in val if v is not None and not (isinstance(v, float) and np.isnan(v))]
        return float(np.mean(valid)) if valid else 0.0
    return float(val)

faith_score = safe_score(results['faithfulness'])
relev_score = safe_score(results['answer_relevancy'])

with open('evaluation_results.txt', 'w') as f:
    f.write('='*50 + '\n')
    f.write('EVALUATION RESULTS - ' + str(np.datetime64('now')) + '\n')
    f.write('='*50 + '\n')
    f.write(f'Faithfulness:      {faith_score:.2f}  (threshold: {FAITHFULNESS_THRESHOLD})\n')
    f.write(f'Answer Relevancy:  {relev_score:.2f}  (threshold: {RELEVANCY_THRESHOLD})\n')
    f.write('\nDataset Summary:\n')
    f.write(f'  - Questions evaluated: {len(eval_rows)}\n')
    f.write(f'  - Models used: Llama-3.3-70b (Generation), Llama-3.3-70b (Evaluation)\n')
    f.write('='*50 + '\n')

print('\n' + '='*50)
print('EVALUATION RESULTS')
print('='*50)
print(f'Faithfulness:      {faith_score:.2f}  (threshold: {FAITHFULNESS_THRESHOLD})')
print(f'Answer Relevancy:  {relev_score:.2f}  (threshold: {RELEVANCY_THRESHOLD})')
print()

# ── CI GATE ───────────────────────────────────────────────────────
passed = faith_score >= FAITHFULNESS_THRESHOLD and relev_score >= RELEVANCY_THRESHOLD

if passed:
    print('Overall: PASS - quality above threshold, safe to deploy')
    print('='*50)
    sys.exit(0)
else:
    print('Overall: FAIL - quality regression detected!')
    if faith_score < FAITHFULNESS_THRESHOLD:
        print(f'  -> Faithfulness too low. Check for hallucinations.')
    if relev_score < RELEVANCY_THRESHOLD:
        print(f'  -> Relevancy too low. Check your retrieval quality.')
    print('='*50)
    sys.exit(1)