"""Intelligent document processing: load, chunk, and extract metadata."""
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from app.config import CHUNK_SIZE, CHUNK_OVERLAP


def load_document(path: str):
    loader = PyPDFLoader(path) if path.endswith(".pdf") else TextLoader(path)
    return loader.load()


def chunk_documents(docs):
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    return splitter.split_documents(docs)
