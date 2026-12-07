"""Multi-agent workflow built with LangGraph: router -> retriever -> analyst -> reviewer."""
from typing import TypedDict, List
from langgraph.graph import StateGraph, END
from app.rag.vector_store import semantic_search
from app.rag.chain import answer, llm


class State(TypedDict, total=False):
    question: str
    route: str
    docs: List
    draft: str
    final: str


def router(state: State) -> State:
    q = state["question"].lower()
    return {"route": "general" if q.startswith(("hi", "hello")) else "rag"}


def retriever(state: State) -> State:
    return {"docs": semantic_search(state["question"])}


def analyst(state: State) -> State:
    if state.get("route") == "general":
        return {"draft": llm.invoke(state["question"]).content}
    return {"draft": answer(state["question"], state.get("docs", []))}


def reviewer(state: State) -> State:
    check = llm.invoke(f"Fix any unsupported claims and return the final answer:\n{state['draft']}")
    return {"final": check.content}


def build_workflow():
    g = StateGraph(State)
    for name, fn in [("router", router), ("retriever", retriever), ("analyst", analyst), ("reviewer", reviewer)]:
        g.add_node(name, fn)
    g.set_entry_point("router")
    g.add_conditional_edges("router", lambda s: s["route"], {"rag": "retriever", "general": "analyst"})
    g.add_edge("retriever", "analyst")
    g.add_edge("analyst", "reviewer")
    g.add_edge("reviewer", END)
    return g.compile()
