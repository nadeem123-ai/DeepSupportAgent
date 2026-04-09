"""
LangGraph DAG definition.
Wires all nodes into a directed acyclic graph with conditional routing.
"""
from typing import TypedDict, Any, Optional
from langgraph.graph import StateGraph, END
from functools import partial

from agent.nodes.graph_nodes import (
    input_guardrail_node,
    intent_classification_node,
    memory_retrieval_node,
    react_node,
    output_guardrail_node,
    memory_update_node,
)
from agent.memory.store import AgentMemory
from agent.tools.support_tools import get_tools
from observability.tracer import Tracer


# ── State schema ──────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    # Input
    session_id: str
    user_input: str
    memory: Any               # AgentMemory instance

    # Guardrail flags
    blocked: bool
    block_reason: str

    # Classification output
    classification: dict

    # Memory context
    working_memory: list
    episodic_context: list
    skill_context: list

    # Agent outputs
    agent_response: str
    thoughts: list
    iterations: int

    # Final
    final_response: str
    output_flagged: bool


# ── Routing functions ─────────────────────────────────────────────────────────

def route_after_guardrail(state: AgentState) -> str:
    """Skip the rest of the graph if input is blocked."""
    return "blocked" if state.get("blocked") else "classify"


# ── Graph builder ─────────────────────────────────────────────────────────────

def build_graph(memory: AgentMemory, session_id: str, tracer: Optional[Tracer] = None):
    tools = get_tools(memory, session_id)

    # Wrap react_node with tools injected
    react_with_tools = partial(react_node, tools=tools)

    graph = StateGraph(AgentState)

    # Register nodes
    graph.add_node("input_guardrail",   input_guardrail_node)
    graph.add_node("classify",          intent_classification_node)
    graph.add_node("memory_retrieval",  memory_retrieval_node)
    graph.add_node("react",             react_with_tools)
    graph.add_node("output_guardrail",  output_guardrail_node)
    graph.add_node("memory_update",     memory_update_node)
    graph.add_node("blocked_node",      lambda s: s)
    # Entry point
    graph.set_entry_point("input_guardrail")

    # Conditional routing after guardrail
    graph.add_conditional_edges(
        "input_guardrail",
        route_after_guardrail,
        {"blocked": "blocked_node", "classify": "classify"},
    )

    # Linear flow
    graph.add_edge("classify",         "memory_retrieval")
    graph.add_edge("memory_retrieval", "react")
    graph.add_edge("react",            "output_guardrail")
    graph.add_edge("output_guardrail", "memory_update")
    graph.add_edge("memory_update",    END)
    graph.add_edge("blocked_node",          END)

    return graph.compile()


# ── High-level run function ───────────────────────────────────────────────────

def run_agent(
    user_input: str,
    session_id: str,
    memory: AgentMemory,
    tracer: Optional[Tracer] = None,
) -> dict:
    graph = build_graph(memory, session_id, tracer)

    initial_state: AgentState = {
        "session_id": session_id,
        "user_input": user_input,
        "memory": memory,
        "blocked": False,
        "block_reason": "",
        "classification": {},
        "working_memory": [],
        "episodic_context": [],
        "skill_context": [],
        "agent_response": "",
        "thoughts": [],
        "iterations": 0,
        "final_response": "",
        "output_flagged": False,
    }

    result = graph.invoke(initial_state)

    if tracer:
        tracer.log(
            session_id=session_id,
            user_input=user_input,
            response=result.get("final_response", ""),
            classification=result.get("classification", {}),
            thoughts=result.get("thoughts", []),
            iterations=result.get("iterations", 0),
            flagged=result.get("output_flagged", False),
        )

    return result
