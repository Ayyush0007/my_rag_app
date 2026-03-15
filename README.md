# Advanced RAG Pipeline: Hybrid Retrieval & Automated Evaluation

![RAG Project Banner](assets/rag_banner.png)

## Overview
This repository contains a high-performance **Retrieval-Augmented Generation (RAG)** system designed for precise information extraction and document-grounded Q&A. The pipeline integrates **Hybrid Search** (Keyword + Semantic), **Context Reranking**, and automated quality gates using the **Ragas** framework to minimize hallucinations and ensure enterprise-grade reliability.

The system is optimized for technical and historical documentation, providing cited answers with extreme context adherence.

---

## Core Features

### 🔍 Hybrid Semantic Retrieval
By combining **BM25** (Term Frequency) with **FAISS** (Dense Vector Search), the system captures both exact keyword matches and high-level conceptual meaning. This dual-approach ensures that specific names, dates, and locations are retrieved as effectively as abstract concepts.

### 🎯 Cross-Encoder Reranking
Retrieved chunks are passed through a `Cross-Encoder/ms-marco-MiniLM-L-6-v2` reranker. This final filter scores the relationship between the query and each context block, ensuring only the most relevant top-k chunks reach the LLM, significantly improving the **Faithfulness** score.

### 🧪 Automated Quality Gates (Ragas)
The project includes a robust evaluation suite using the **Ragas** framework. Every update is benchmarked against a **Golden Dataset** to calculate:
*   **Faithfulness**: Does the answer come solely from the context?
*   **Answer Relevancy**: Does the answer actually address the user's intent?
*   **CI/CD Integration**: A performance gate (`ci_gate.sh`) blocks deployment if accuracy metrics regress.

---

## Technical Stack
*   **LLM**: Llama-3.3-70B (via Groq for low-latency generation)
*   **Vector Store**: FAISS
*   **Embeddings**: HuggingFace `all-MiniLM-L6-v2`
*   **Reranker**: Cross-Encoder (MiniLM-L6)
*   **Orchestration**: LangChain
*   **Evaluation**: Ragas Framework

---

## Repository Structure

*   `ingest.py`: Handles document splitting (`RecursiveCharacterTextSplitter`) and vector store initialization.
*   `ask.py`: The main interactive query engine with hybrid search and reranking logic.
*   `evaluate.py`: The Ragas evaluation pipeline for scoring performance against ground truth.
*   `prompts.yaml`: Version-controlled prompt templates for manageable engineering.
*   `ci_gate.sh`: Shell script for automated unit-testing and quality verification.
*   `assets/`: Documentation assets, including architecture diagrams and audit snapshots.

---

## Execution Audit & Proof
Below is a snapshot of the RAG pipeline generating a cited response. Notice the multi-source grounding and source citation enforcement.

![RAG Terminal Execution](assets/rag_terminal.png)

---

## Quick Start

### 1. Installation
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Ingestion
Place your PDFs in the `/pdfs` folder and run:
```bash
python ingest.py
```

### 3. Querying
To start the interactive RAG loop:
```bash
python ask.py
```

### 4. Evaluation
To run the full Ragas audit and verify deployment safety:
```bash
python evaluate.py
```

---
*This project is part of the Advanced AI Engineering Portfolio.*
