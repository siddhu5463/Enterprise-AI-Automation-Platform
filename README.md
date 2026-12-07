# Enterprise AI Automation Platform

An AI automation platform for enterprise workflows. It combines Large Language Models (LLMs), Retrieval-Augmented Generation (RAG), and multi-agent workflows built with **Python, LangChain, and LangGraph**.

> Demo / reference implementation.

## Features
- **Intelligent document processing**: load, chunk, and extract structured data from PDFs and text.
- **Semantic search**: embeddings stored in a vector database (FAISS / Chroma).
- **RAG pipeline**: grounded answers with source citations.
- **Multi-agent workflows**: LangGraph router → retriever → analyst → reviewer agents.
- **API integrations**: FastAPI service exposing ingest, search, and workflow endpoints.
- **LLM evaluation**: faithfulness, relevance, and latency metrics.

## Architecture
```
Documents ─► Ingestion (loader, chunker, extractor) ─► Embeddings ─► Vector DB
                                                                     │
User ─► FastAPI ─► LangGraph Workflow ─► Router ─► Retriever ─► Analyst ─► Reviewer ─► Answer
                                                                     │
                                                          Evaluation (metrics, logs)
```

## Project layout
```
app/
  ingestion/   document loading and chunking
  rag/         vector store and retrieval chain
  agents/      LangGraph multi-agent workflow
  evaluation/  LLM evaluation metrics
  api/         FastAPI endpoints
tests/
```

## Quick start
```bash
pip install -r requirements.txt
cp .env.example .env   # add your OPENAI_API_KEY
uvicorn app.api.main:app --reload
```

Example:
```bash
curl -X POST localhost:8000/ingest -F "file=@contract.pdf"
curl -X POST localhost:8000/ask -H "Content-Type: application/json" -d '{"question":"What is the renewal date?"}'
```

## Tech stack
Python · LangChain · LangGraph · OpenAI · FAISS / Chroma · FastAPI · Pydantic · Docker
