"""FastAPI interface. Keep one thread_id per conversation/approval request."""
from typing import Any
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from langgraph.types import Command
from .graph import graph

app = FastAPI(title="Student Support Agent", version="0.1.0")


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1000)
    thread_id: str = Field(min_length=1, max_length=100)


class ApprovalRequest(BaseModel):
    thread_id: str
    approved: bool


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/chat")
def chat(req: AskRequest) -> dict[str, Any]:
    try:
        result = graph.invoke({"question": req.question}, config={"configurable": {"thread_id": req.thread_id}})
        state = graph.get_state({"configurable": {"thread_id": req.thread_id}})
        if state.next:
            return {"status": "approval_required", "thread_id": req.thread_id, "request": result.get("__interrupt__", [])}
        return {"status": "complete", "answer": result.get("answer", ""), "sources": result.get("sources", []), "order": result.get("order")}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/approval")
def approval(req: ApprovalRequest) -> dict[str, Any]:
    config = {"configurable": {"thread_id": req.thread_id}}
    state = graph.get_state(config)
    if not state.next:
        raise HTTPException(status_code=404, detail="No pending approval for this thread.")
    result = graph.invoke(Command(resume={"approved": req.approved}), config=config)
    return {"status": "complete", "answer": result.get("answer", "")}

