# Production Customer Support Agent
**100% Free & Local — No paid APIs, no cloud services**

Built with: Ollama · LangGraph · ChromaDB · FastAPI · SQLite

---

## Architecture

```
User Query
    │
    ▼
Input Guardrails     ← PII redaction, injection detection, toxicity
    │
    ▼
Intent Classification ← FAQ / complaint / order / billing / technical
    │
    ▼
Memory Retrieval     ← T1: working (RAM) | T2: episodic (ChromaDB) | T3: skills (JSON)
    │
    ▼
ReAct Loop (Ollama)  ← Reason → Tool call → Observe → Repeat (max 5x)
    │
    ▼
Output Guardrails    ← Hallucination check, toxicity, PII scrub
    │
    ▼
Response + Trace     ← SQLite observability log
```

---

## Quick Start

### Option A — CLI (simplest)

```bash
# 1. Pull the model
ollama pull llama3.1:8b

# 2. Install dependencies
pip install -r requirements.txt

# 3. Copy env
cp .env.example .env

# 4. Run
python main.py
```

### Option B — Docker (recommended for production)

```bash
# Starts Ollama + pulls model + starts API
docker compose up -d

# Test it
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Where is my order ORD-002?"}'
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/chat` | Send a message, get a response |
| GET | `/traces` | View recent conversation traces |
| GET | `/traces/stats` | Intent distribution, flagged count |
| GET | `/traces/session/{id}` | All traces for a session |
| DELETE | `/session/{id}` | Clear session memory |
| WS | `/ws/{session_id}` | Real-time WebSocket chat |
| GET | `/health` | Health check |

### Example request
```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "I want to return my order, I am not happy",
    "session_id": "user-123"
  }'
```

### Example response
```json
{
  "session_id": "user-123",
  "response": "I'm sorry to hear that! I can help you initiate a return...",
  "intent": "complaint",
  "urgency": "medium",
  "sentiment": "negative",
  "react_iterations": 2,
  "flagged": false
}
```

---

## Adding Your Own Knowledge Base

Drop `.json` files into `data/knowledge_base/`. Format:

```json
[
  {
    "question": "What is your warranty policy?",
    "answer": "All products come with a 1-year warranty...",
    "tags": ["warranty", "repair"]
  }
]
```

The agent loads these automatically on startup.

---

## Running Tests

```bash
pytest tests/ -v
```

---

## Project Structure

```
support-agent/
├── main.py                          # CLI entrypoint
├── requirements.txt
├── docker-compose.yml
├── Dockerfile
├── .env.example
│
├── agent/
│   ├── graph.py                     # LangGraph DAG
│   ├── nodes/graph_nodes.py         # All node functions
│   ├── tools/support_tools.py       # Agent tools
│   └── memory/store.py              # 3-tier memory
│
├── guardrails/checks.py             # Input + output safety
├── observability/tracer.py          # SQLite tracing
├── api/server.py                    # FastAPI server
├── config/settings.py               # Config / env loader
│
├── data/
│   ├── knowledge_base/faqs.json     # Your knowledge base
│   ├── chroma_db/                   # Vector memory (auto-created)
│   ├── traces.db                    # Observability logs (auto-created)
│   ├── tickets.jsonl                # Support tickets (auto-created)
│   └── escalations.jsonl            # Escalations (auto-created)
│
└── tests/test_guardrails.py
```

---

## Switching Models

Edit `.env`:
```
OLLAMA_MODEL=llama3.2:3b      # faster, lighter
OLLAMA_MODEL=llama3.1:8b      # default, balanced
OLLAMA_MODEL=mistral:7b       # good alternative
OLLAMA_MODEL=qwen2.5:7b       # strong multilingual
```

Then: `ollama pull <model-name>`

---

## Cost
**$0.00** — everything runs on your machine.
