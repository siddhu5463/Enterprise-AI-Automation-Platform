"""RAG answer generation with source citations."""
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from app.config import LLM_MODEL

llm = ChatOpenAI(model=LLM_MODEL, temperature=0)

PROMPT = ChatPromptTemplate.from_template(
    "Answer using only the context. Cite sources as [n].\n\nContext:\n{context}\n\nQuestion: {question}"
)


def format_context(docs):
    return "\n\n".join(f"[{i+1}] {d.page_content}" for i, d in enumerate(docs))


def answer(question: str, docs) -> str:
    return (PROMPT | llm).invoke({"context": format_context(docs), "question": question}).content
