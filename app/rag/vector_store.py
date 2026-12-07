"""Vector database and semantic search."""
import os
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from app.config import EMBED_MODEL, VECTOR_DIR

_embeddings = OpenAIEmbeddings(model=EMBED_MODEL)


def get_store():
    if os.path.exists(VECTOR_DIR):
        return FAISS.load_local(VECTOR_DIR, _embeddings, allow_dangerous_deserialization=True)
    return None


def add_documents(chunks):
    store = get_store()
    if store:
        store.add_documents(chunks)
    else:
        store = FAISS.from_documents(chunks, _embeddings)
    store.save_local(VECTOR_DIR)
    return len(chunks)


def semantic_search(query: str, k: int = 4):
    store = get_store()
    return store.similarity_search(query, k=k) if store else []
