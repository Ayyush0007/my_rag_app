# monitored_ask.py  -  Phase 1: Full tracing on every RAG request (Adapted to Langfuse v4 SDK)
import os, json, time, yaml
from dotenv import load_dotenv
from langfuse import Langfuse
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder
from metrics import log_query


load_dotenv()

# ── INIT LANGFUSE ────────────────────────────────────────────────
# Langfuse v4 uses an observation-centric API based on OpenTelemetry
langfuse_client = Langfuse()
print('Langfuse (v4) connected. Traces will appear in your dashboard.')

# ── LOAD RAG SYSTEM (Using existing FAISS + Groq stack) ──────────────────
print('Loading prompt config...')
with open('prompts.yaml', 'r') as f:
    config = yaml.safe_load(f)
prompt_config = config['rag_prompt']
PROMPT_VERSION = prompt_config['version']

print('Loading embeddings and FAISS...')
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
db = FAISS.load_local("faiss_db", embeddings, allow_dangerous_deserialization=True)
vector_retriever = db.as_retriever(search_kwargs={'k': 3})

print('Loading BM25 keyword retriever...')
with open('chunks.json', 'r') as f:
    chunks_data = json.load(f)
docs_for_bm25 = [
    Document(page_content=c['text'], metadata={'source': c['source'], 'page': c['page']})
    for c in chunks_data
]
bm25_retriever = BM25Retriever.from_documents(docs_for_bm25)
bm25_retriever.k = 3

print('Loading reranker model...')
reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

print('Initializing Groq...')
llm = ChatGroq(
    model='llama-3.3-70b-versatile',
    temperature=0,
    api_key=os.environ.get('GROQ_API_KEY')
)

# ── COST TRACKING (Estimated for Llama 3.3 70B on Groq) ──────────
INPUT_COST_PER_TOKEN  = 0.59 / 1_000_000
OUTPUT_COST_PER_TOKEN = 0.79 / 1_000_000

def estimate_cost(input_tokens: int, output_tokens: int) -> float:
    return round(input_tokens * INPUT_COST_PER_TOKEN + output_tokens * OUTPUT_COST_PER_TOKEN, 6)

# ── MAIN TRACED QUERY FUNCTION ───────────────────────────────────
def ask_with_tracing(question: str) -> dict:
    total_start = time.time()
    
    # In v4, we use start_as_current_observation. The first one becomes the Trace root.
    # use as_type="span" for general operations.
    with langfuse_client.start_as_current_observation(
        name='rag-query',
        as_type='span',
        input={'question': question},
        metadata={'prompt_version': PROMPT_VERSION, 'stack': 'Groq-FAISS-MiniLM'}
    ) as trace:

        # ── STEP 1: BM25 Retrieval ──────────────────────────────────
        with langfuse_client.start_as_current_observation(name='bm25-retrieval', as_type='span', input={'query': question}) as span_bm25:
            t0 = time.time()
            bm25_docs = bm25_retriever.invoke(question)
            bm25_time = round(time.time() - t0, 3)
            span_bm25.update(output={'chunks_retrieved': len(bm25_docs), 'latency_s': bm25_time})

        # ── STEP 2: Vector Retrieval ────────────────────────────────
        with langfuse_client.start_as_current_observation(name='vector-retrieval', as_type='span', input={'query': question}) as span_vec:
            t0 = time.time()
            vec_docs = vector_retriever.invoke(question)
            vec_time = round(time.time() - t0, 3)
            span_vec.update(output={'chunks_retrieved': len(vec_docs), 'latency_s': vec_time})

        # ── STEP 3: Combine + Dedup ─────────────────────────────────
        all_docs = {d.page_content: d for d in bm25_docs + vec_docs}.values()
        all_docs = list(all_docs)

        # ── STEP 4: Reranking ───────────────────────────────────────
        with langfuse_client.start_as_current_observation(name='reranking', as_type='span', input={'chunks_to_rerank': len(all_docs)}) as span_rerank:
            t0 = time.time()
            pairs  = [[question, d.page_content] for d in all_docs]
            scores = reranker.predict(pairs)
            reranked = [d for _, d in sorted(zip(scores, all_docs), key=lambda x: x[0], reverse=True)[:3]]
            rerank_time = round(time.time() - t0, 3)
            span_rerank.update(output={'chunks_after_rerank': len(reranked), 'latency_s': rerank_time})

        # ── STEP 5: Build context ───────────────────────────────────
        context = '\n\n'.join(
            f'[Source: {d.metadata.get("source","?")}, Page {d.metadata.get("page","?")}]\n{d.page_content}'
            for d in reranked
        )
        sources = ', '.join(set(f"{d.metadata.get('source','?')} p.{d.metadata.get('page','?')}" for d in reranked))

        # ── STEP 6: LLM Generation ──────────────────────────────────
        filled_prompt = prompt_config['template'].format(summaries=context, question=question)
        input_tokens  = len(filled_prompt.split())

        # Use as_type="generation" for LLM calls
        with langfuse_client.start_as_current_observation(
            name='llm-generation',
            as_type='generation',
            input={'prompt_version': PROMPT_VERSION, 'context_chunks': len(reranked)},
            model='llama-3.3-70b-versatile',
            metadata={'temperature': 0}
        ) as span_llm:
            t0 = time.time()
            response = llm.invoke(filled_prompt)
            llm_time = round(time.time() - t0, 3)
            raw_answer    = response.content
            output_tokens = len(raw_answer.split())
            cost          = estimate_cost(input_tokens, output_tokens)
            
            span_llm.update(output={
                'answer_preview': raw_answer[:100],
                'latency_s': llm_time,
                'input_tokens_est': input_tokens,
                'output_tokens_est': output_tokens,
                'cost_usd': cost
            })

        # ── STEP 7: Citation enforcement ────────────────────────────
        found = 'ANSWER_NOT_FOUND' not in raw_answer and bool(sources.strip())
        final_answer = raw_answer if found else 'I could not find this in your documents.'

        total_latency = round(time.time() - total_start, 3)

        # ── Update top-level trace with final result ─────────────────
        trace.update(
            output={'answer': final_answer, 'found': found, 'sources': sources},
            metadata={
                'total_latency_s': total_latency,
                'cost_usd': cost,
                'citation_found': found,
                'chunks_used': len(reranked),
                'prompt_version': PROMPT_VERSION,
            }
        )

        log_query(
            latency_s=total_latency,
            cost_usd=cost,
            found=found,
            chunks=len(reranked)
        )

        return {
            'answer': final_answer,
            'sources': sources if found else 'N/A',
            'found': found,
            'total_latency_s': total_latency,
            'cost_usd': cost,
        }

# ── INTERACTIVE LOOP ─────────────────────────────────────────────
print(f'\nMonitored RAG ready! (prompt v{PROMPT_VERSION})')
print('Every query is traced in Langfuse. Type quit to exit.\n')

while True:
    try:
        question = input('Your question: ')
        if question.lower() == 'quit':
            langfuse_client.flush()
            break
        result = ask_with_tracing(question)
        print(f'\nAnswer: {result["answer"]}')
        if result['found']:
            print(f'Sources: {result["sources"]}')
        print(f'Latency: {result["total_latency_s"]}s | Cost: ${result["cost_usd"]} | ', end='')
        print(f'Trace: check your Langfuse dashboard\n')
    except KeyboardInterrupt:
        langfuse_client.flush()
        break
    except Exception as e:
        print(f"\n[Error] {e}")
