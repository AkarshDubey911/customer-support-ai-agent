"""Intent router and interrupt-based refund approval workflow."""
from typing import TypedDict, Any
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt
from langgraph.checkpoint.memory import MemorySaver
from .rag import answer_policy
from .tools import lookup_order, refund_result


class SupportState(TypedDict, total=False):
    question: str
    intent: str
    answer: str
    sources: list[dict[str, Any]]
    order: dict[str, Any]
    approved: bool


def classify(state: SupportState) -> dict:
    q = state["question"].lower()
    if any(w in q for w in ("refund", "money back", "return my payment")):
        intent = "refund"
    elif "order" in q and any(ch.isdigit() for ch in q):
        intent = "order"
    else:
        intent = "faq"
    return {"intent": intent}


def route(state: SupportState) -> str:
    return state["intent"]


def faq(state: SupportState) -> dict:
    result = answer_policy(state["question"])
    return {"answer": result["answer"], "sources": result["sources"]}


def order(state: SupportState) -> dict:
    import re
    found = re.search(r"\b\d{3,}\b", state["question"])
    result = lookup_order(found.group(0)) if found else {"found": False, "message": "Please include your order number."}
    return {"order": result, "answer": str(result)}


def refund(state: SupportState) -> dict:
    decision = interrupt({"type": "refund_approval", "question": state["question"], "message": "Approve or reject this demo refund request."})
    approved = decision is True or (isinstance(decision, dict) and decision.get("approved") is True)
    return {"approved": approved, "answer": refund_result(approved)}


builder = StateGraph(SupportState)
builder.add_node("classify", classify)
builder.add_node("faq", faq)
builder.add_node("order", order)
builder.add_node("refund", refund)
builder.add_edge(START, "classify")
builder.add_conditional_edges("classify", route, {"faq": "faq", "order": "order", "refund": "refund"})
builder.add_edge("faq", END)
builder.add_edge("order", END)
builder.add_edge("refund", END)
graph = builder.compile(checkpointer=MemorySaver())

