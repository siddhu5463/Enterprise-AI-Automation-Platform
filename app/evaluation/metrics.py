"""LLM evaluation: faithfulness, relevance, and latency."""
import time
from app.rag.chain import llm


def _score(prompt: str) -> float:
    try:
        return float(llm.invoke(prompt + "\nReply with a number from 0 to 1 only.").content.strip())
    except ValueError:
        return 0.0


def evaluate(question: str, answer: str, context: str) -> dict:
    start = time.time()
    return {
        "faithfulness": _score(f"Is this answer supported by the context?\nContext: {context}\nAnswer: {answer}"),
        "relevance": _score(f"Does this answer address the question?\nQuestion: {question}\nAnswer: {answer}"),
        "eval_latency_s": round(time.time() - start, 2),
    }
