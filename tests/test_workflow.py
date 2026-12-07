from app.agents.workflow import router


def test_router_rag():
    assert router({"question": "What is our refund policy?"})["route"] == "rag"


def test_router_general():
    assert router({"question": "hello there"})["route"] == "general"
