import json
import logging
import uuid
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

from backend import travel_graph  

app = FastAPI(title="AI Travel Planner")
INDEX = Path(__file__).parent / "templates" / "index.html"


class PlanRequest(BaseModel):
    query: str = Field(min_length=3, max_length=2000)
    thread_id: str | None = None


def line(payload: dict) -> str:
    return json.dumps(payload, default=str) + "\n"


def run(req: PlanRequest):
    thread_id = req.thread_id or f"user_{uuid.uuid4().hex}"
    state = {
        "messages": [HumanMessage(content=req.query)],
        "user_query": req.query,
        "flight_results": "",
        "hotel_results": "",
        "itinerary": "",
        "llm_calls": 0,
    }
    config = {"configurable": {"thread_id": thread_id}}
    try:
        for update in travel_graph.stream(state, config=config, stream_mode="updates"):
            for node, output in update.items():
                event = {"type": "step", "node": node}
                if node == "final_agent":
                    event["answer"] = output["messages"][-1].content
                    event["thread_id"] = thread_id
                yield line(event)
    except Exception:
        logging.exception("Travel graph failed")
        yield line({"type": "error", "message": "Planning failed. Check the server log, then try again."})


@app.get("/")
def home():
    return FileResponse(INDEX)


@app.post("/api/plan")
def plan(req: PlanRequest):
    return StreamingResponse(run(req), media_type="application/x-ndjson")
