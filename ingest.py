# ingest.py (Phase 2)
import os, json
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

print('Step 1: Loading PDFs...')
loader = PyPDFDirectoryLoader('pdfs')
documents = loader.load()
print(f'  Loaded {len(documents)} pages')

print('Step 2: Splitting into chunks...')
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
chunks = splitter.split_documents(documents)
print(f'  Created {len(chunks)} chunks')

print('Step 3: Saving chunks for BM25...')
chunks_data = [
    {'text': c.page_content, 'source': c.metadata.get('source', ''), 'page': c.metadata.get('page', 0)}
    for c in chunks
]
with open('chunks.json', 'w') as f:
    json.dump(chunks_data, f)
print(f'  Saved {len(chunks_data)} chunks to chunks.json')

print('Step 4: Creating embeddings and storing in FAISS...')
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
db = FAISS.from_documents(documents=chunks, embedding=embeddings)
db.save_local("faiss_db")
print('Done! Files created: faiss_db/ and chunks.json')