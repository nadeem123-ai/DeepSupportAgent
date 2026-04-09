"""
FastAPI server — REST and WebSocket endpoints.
"""
import uuid
import time
from contextlib import asynccontextmanager
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from agent.graph import run_agent
from agent.memory.store import AgentMemory
from observability.tracer import Tracer
from config.settings import get_settings

settings = get_settings()

# ── App-level singletons ──────────────────────────────────────────────────────
tracer = Tracer()
sessions: dict[str, AgentMemory] = {}   # session_id -> memory


def get_or_create_memory(session_id: str) -> AgentMemory:
    if session_id not in sessions:
        sessions[session_id] = AgentMemory()
    return sessions[session_id]


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("✅ Support Agent API ready")
    yield
    print("🛑 Shutting down")


app = FastAPI(
    title="Production Customer Support Agent",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / Response models ─────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str
    session_id: str = ""


class ChatResponse(BaseModel):
    session_id: str
    response: str
    intent: str
    urgency: str
    sentiment: str
    react_iterations: int
    flagged: bool


# ── REST endpoints ────────────────────────────────────────────────────────────

@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    session_id = req.session_id or str(uuid.uuid4())
    memory = get_or_create_memory(session_id)

    t0 = time.time()
    try:
        result = run_agent(
            user_input=req.message,
            session_id=session_id,
            memory=memory,
            tracer=tracer,
        )
    except Exception as e:
        tracer.log_error(session_id, "agent_error", str(e))
        raise HTTPException(status_code=500, detail=str(e))

    classification = result.get("classification", {})
    return ChatResponse(
        session_id=session_id,
        response=result.get("final_response", "Sorry, something went wrong."),
        intent=classification.get("intent", "other"),
        urgency=classification.get("urgency", "medium"),
        sentiment=classification.get("sentiment", "neutral"),
        react_iterations=result.get("iterations", 0),
        flagged=result.get("output_flagged", False),
    )


@app.delete("/session/{session_id}")
async def clear_session(session_id: str):
    if session_id in sessions:
        sessions[session_id].working.clear()
        del sessions[session_id]
    return {"cleared": session_id}


@app.get("/traces")
async def get_traces(limit: int = 20):
    return tracer.get_recent(limit=limit)


@app.get("/traces/stats")
async def get_stats():
    return tracer.get_stats()


@app.get("/traces/session/{session_id}")
async def get_session_traces(session_id: str):
    return tracer.get_session(session_id)


@app.get("/health")
async def health():
    return {"status": "ok", "model": settings.ollama_model}


# ── WebSocket endpoint (real-time chat) ───────────────────────────────────────

@app.websocket("/ws/{session_id}")
async def websocket_chat(websocket: WebSocket, session_id: str):
    await websocket.accept()
    memory = get_or_create_memory(session_id)

    try:
        while True:
            user_message = await websocket.receive_text()
            try:
                result = run_agent(
                    user_input=user_message,
                    session_id=session_id,
                    memory=memory,
                    tracer=tracer,
                )
                await websocket.send_json({
                    "response": result.get("final_response", ""),
                    "intent": result.get("classification", {}).get("intent", ""),
                    "flagged": result.get("output_flagged", False),
                })
            except Exception as e:
                await websocket.send_json({"error": str(e)})
    except WebSocketDisconnect:
        pass
