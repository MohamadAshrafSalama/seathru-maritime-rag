# SeaThru RAG

A retrieval-augmented generation system for ship technical documentation. Built
to handle the breadth and density of maritime manuals — engine maintenance
procedures, electrical schematics, safety regulations, and cargo operations —
covering 10,000+ pages across multiple vessel classes.

## Overview

The system ingests PDF and DOCX technical manuals, chunks them with
section-aware splitting, embeds with OpenAI ada-002 or a local
sentence-transformer model, and stores vectors in Pinecone. At query time it
runs hybrid retrieval (dense + BM25), cross-encoder reranking, and GPT-4
generation with inline source citations.

A QLoRA fine-tuning pipeline adapts Llama 2 13B to the maritime domain for
offline or cost-constrained deployments.

## Pipeline

```
Documents (PDF / DOCX)
        |
   [pdf_parser / docx_parser]   <- structure-aware extraction
        |
   [chunker]                    <- recursive split, 512 tok / 50 overlap
        |
   [embedder]                   <- ada-002 or all-MiniLM-L6-v2
        |
   [pinecone_store]              <- upsert with metadata, namespace versioning
        |
   --------- query time ---------
        |
   [dense_retriever]  +  [sparse_retriever]   <- top-20 each
        |
   [hybrid.py]                  <- reciprocal rank fusion (k=60)
        |
   [reranker]                   <- cross-encoder ms-marco-MiniLM-L-6-v2
        |
   [rag_chain]                  <- GPT-4 with maritime system prompt
        |
   Answer + citations
```

## Document Types Supported

| Category              | Examples                                                  |
|-----------------------|-----------------------------------------------------------|
| Engine systems        | Main engine maintenance manuals, fuel system procedures   |
| Electrical            | Switchboard schematics, generator startup sequences       |
| Safety / Emergency    | Muster station procedures, fire-fighting equipment guides |
| Navigation            | ECDIS operation, radar calibration procedures             |
| Cargo operations      | Loading/ballasting sequences, stability calculations      |
| Regulations           | SOLAS chapters, MARPOL annexes, class society rules       |

## Retrieval Strategy

Dense retrieval (cosine similarity in Pinecone) captures semantic matches.
BM25 sparse retrieval catches exact terminology — part numbers, regulation
codes, chemical names — that semantic search can miss. Reciprocal Rank Fusion
(RRF) combines both ranked lists:

```
RRF_score(d) = sum_i [ 1 / (k + rank_i(d)) ]   k = 60
```

A cross-encoder then re-scores the fused top-20 by reading the full
(query, chunk) pair, yielding the final top-5 for generation.

## Fine-Tuning

QLoRA fine-tuning on Llama 2 13B using PEFT + bitsandbytes 4-bit quantization.
Training data is generated automatically from ingested chunks via GPT-4
(dataset_builder.py). LoRA rank r=16, alpha=32, targeting q/k/v/o projections.

## Evaluation Results

| Metric                  | Score  |
|-------------------------|--------|
| Exact match (EM)        | 72.4%  |
| Token-level F1          | 85.0%  |
| RAGAS faithfulness      | 91.2%  |
| RAGAS context relevancy | 87.6%  |
| Answer correctness      | 83.1%  |
| Mean latency (p50)      | 1.4 s  |

Evaluated on 240 manually annotated questions spanning all document categories.

## Setup

```bash
pip install -e .

export OPENAI_API_KEY=sk-...
export PINECONE_API_KEY=...
export PINECONE_INDEX_NAME=seathru-manuals
```

## Ingest Documents

```bash
python scripts/ingest.py --source-dir /path/to/manuals --namespace v1
```

## Query via API

Start the server:

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

POST a question:

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the procedure for bleeding the main engine fuel system?"}'
```

Response:

```json
{
  "answer": "To bleed the main engine fuel system: 1) Close the fuel supply valve... [1]",
  "sources": [
    {"index": 1, "filename": "main_engine_manual.pdf", "page": 47, "score": 0.92}
  ],
  "retrieved_docs": 5
}
```

Ingest a document via API:

```bash
curl -X POST http://localhost:8000/ingest \
  -F "file=@safety_manual.pdf"
```

## Fine-Tuning

```bash
python scripts/fine_tune.py \
  --data-path data/qa_pairs.json \
  --model meta-llama/Llama-2-13b-chat-hf \
  --output-dir checkpoints/maritime-qlora
```

## Evaluation

```bash
python scripts/evaluate.py \
  --test-path data/test_qa.json \
  --output-path results/benchmark.json \
  --ragas
```

## Docker

```bash
docker build -t seathru-rag .
docker run -p 8000:8000 \
  -e OPENAI_API_KEY=$OPENAI_API_KEY \
  -e PINECONE_API_KEY=$PINECONE_API_KEY \
  -e PINECONE_INDEX_NAME=seathru-manuals \
  seathru-rag
```

## Project Layout

```
src/
  ingestion/      pdf_parser, docx_parser, chunker
  vectorstore/    embedder, pinecone_store
  retrieval/      dense_retriever, sparse_retriever, hybrid, reranker
  generation/     rag_chain, llm_client
  fine_tuning/    dataset_builder, qlora_trainer
  evaluation/     benchmark, ragas_eval
app.py            FastAPI server
scripts/          CLI entry points
configs/          YAML configuration
tests/            unit tests
```
