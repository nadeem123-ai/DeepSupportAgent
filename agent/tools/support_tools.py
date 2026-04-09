"""
Agent tools — all free, no external paid APIs.
Each tool is a plain Python function registered with LangChain.
"""
import json
import time
import httpx
from langchain.tools import tool
from agent.memory.store import AgentMemory


# ── Tool: Knowledge base search ───────────────────────────────────────────────

def make_kb_search_tool(memory: AgentMemory):
    @tool
    def search_knowledge_base(query: str) -> str:
        """Search internal knowledge base for product info, policies, or FAQs."""
        hits = memory.skills.search(query)
        if not hits:
            return "No relevant information found in knowledge base."
        return json.dumps(hits, indent=2)
    return search_knowledge_base


# ── Tool: Recall past conversations ──────────────────────────────────────────

def make_recall_tool(memory: AgentMemory, session_id: str):
    @tool
    def recall_past_interactions(query: str) -> str:
        """Recall semantically similar past customer interactions."""
        results = memory.episodic.recall(query, session_id=session_id, n=3)
        if not results:
            return "No relevant past interactions found."
        return "\n---\n".join(results)
    return recall_past_interactions


# ── Tool: Create support ticket ───────────────────────────────────────────────

def make_ticket_tool(session_id: str):
    @tool
    def create_support_ticket(
        issue_summary: str,
        priority: str = "medium",
        category: str = "general"
    ) -> str:
        """
        Create a support ticket for issues that need human follow-up.
        Priority: low | medium | high | critical
        Category: billing | technical | account | general
        """
        ticket_id = f"TKT-{int(time.time())}"
        ticket = {
            "ticket_id": ticket_id,
            "session_id": session_id,
            "issue": issue_summary,
            "priority": priority,
            "category": category,
            "status": "open",
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        # In production: write to DB / call ticketing API
        # For now: append to local JSONL file
        with open("data/tickets.jsonl", "a") as f:
            f.write(json.dumps(ticket) + "\n")

        return f"Ticket {ticket_id} created (priority: {priority}). A human agent will follow up."
    return create_support_ticket


# ── Tool: Escalate to human ───────────────────────────────────────────────────

def make_escalation_tool(session_id: str):
    @tool
    def escalate_to_human(reason: str) -> str:
        """
        Escalate conversation to a human agent when the issue is too complex
        or the customer is frustrated.
        """
        record = {
            "type": "escalation",
            "session_id": session_id,
            "reason": reason,
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        with open("data/escalations.jsonl", "a") as f:
            f.write(json.dumps(record) + "\n")

        return (
            "I've escalated your case to a human agent. "
            f"Reason: {reason}. "
            "You will be contacted within 24 hours."
        )
    return escalate_to_human


# ── Tool: Check order status (mock) ──────────────────────────────────────────

@tool
def check_order_status(order_id: str) -> str:
    """Look up the status of a customer order by order ID."""
    # Mock data — replace with real DB/API call in production
    mock_orders = {
        "ORD-001": {"status": "delivered", "date": "2025-03-20"},
        "ORD-002": {"status": "in_transit", "date": "2025-03-25"},
        "ORD-003": {"status": "processing", "date": "2025-03-27"},
    }
    order = mock_orders.get(order_id.upper())
    if not order:
        return f"Order {order_id} not found. Please check the order ID."
    return f"Order {order_id}: status='{order['status']}', last updated {order['date']}."


# ── Tool factory: build all tools for a session ───────────────────────────────

def get_tools(memory: AgentMemory, session_id: str) -> list:
    return [
        make_kb_search_tool(memory),
        make_recall_tool(memory, session_id),
        make_ticket_tool(session_id),
        make_escalation_tool(session_id),
        check_order_status,
    ]
