"""FastAPI service exposing ingestion, semantic search, and agent workflows."""
import os, shutil, tempfile, time
from fastapi import FastAPI, UploadFile
from pydantic import BaseModel
from app.ingestion.processor import load_document, chunk_documents
from app.rag.vector_store import add_documents, semantic_search
from app.agents.workflow import build_workflow

app = FastAPI(title="Enterprise AI Automation Platform")
workflow = build_workflow()


class Query(BaseModel):
    question: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ingest")
def ingest(file: UploadFile):
    path = os.path.join(tempfile.gettempdir(), file.filename)
    with open(path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    return {"chunks_indexed": add_documents(chunk_documents(load_document(path)))}


@app.post("/search")
def search(q: Query):
    return [{"content": d.page_content, "metadata": d.metadata} for d in semantic_search(q.question)]


@app.post("/ask")
def ask(q: Query):
    start = time.time()
    result = workflow.invoke({"question": q.question})
    return {"answer": result["final"], "latency_s": round(time.time() - start, 2)}
