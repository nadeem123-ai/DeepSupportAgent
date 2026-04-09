"""
LangGraph node functions.
Each node receives the full AgentState and returns a partial update.
"""
import time
import json
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, BaseMessage

from config.settings import get_settings
from guardrails.checks import check_input, check_output
from agent.memory.store import AgentMemory
from observability.tracer import Tracer

settings = get_settings()


def get_llm(temperature: float = 0.1):
    return ChatOllama(
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        temperature=temperature,
    )


# ── Node: Input guardrails ────────────────────────────────────────────────────

def input_guardrail_node(state: dict) -> dict:
    user_input = state["user_input"]
    result = check_input(user_input)

    if not result.passed:
        return {
            **state,
            "blocked": True,
            "block_reason": result.reason,
            "final_response": f"I'm sorry, I can't help with that. {result.reason}",
        }

    return {
        **state,
        "blocked": False,
        "user_input": result.redacted_text or user_input,
    }


# ── Node: Intent classification ───────────────────────────────────────────────

def intent_classification_node(state: dict) -> dict:
    llm = get_llm(temperature=0.0)
    prompt = f"""Classify the customer support intent. Reply with JSON only.

Customer message: "{state['user_input']}"

Return exactly this JSON:
{{
  "intent": "<one of: faq | complaint | order_status | billing | technical | escalation | other>",
  "urgency": "<low | medium | high>",
  "sentiment": "<positive | neutral | negative | frustrated>",
  "sub_tasks": ["<task1>", "<task2>"]
}}"""

    response = llm.invoke([HumanMessage(content=prompt)])
    try:
        # Strip markdown code fences if present
        raw = str(response.content).strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        classification = json.loads(raw.strip())
    except Exception:
        classification = {
            "intent": "other",
            "urgency": "medium",
            "sentiment": "neutral",
            "sub_tasks": ["Respond to customer query"],
        }

    return {**state, "classification": classification}


# ── Node: Memory retrieval ────────────────────────────────────────────────────

def memory_retrieval_node(state: dict) -> dict:
    memory: AgentMemory = state["memory"]
    query = state["user_input"]

    # Tier 1: working memory (last N messages already in state)
    working = memory.working.get_messages()

    # Tier 2: episodic — semantic search past interactions
    episodic = memory.episodic.recall(query, session_id=state["session_id"], n=3)

    # Tier 3: skill library — keyword search knowledge base
    skills = memory.skills.search(query)

    return {
        **state,
        "working_memory": working,
        "episodic_context": episodic,
        "skill_context": skills,
    }


# ── Node: ReAct planning + execution ─────────────────────────────────────────

def react_node(state: dict, tools: list) -> dict:
    """
    ReAct loop: Reason → Act → Observe → Repeat (max 5 iterations).
    Uses Ollama with tool calling via LangChain.
    """
    llm = get_llm(temperature=0.1)
    llm_with_tools = llm.bind_tools(tools)

    # Build system prompt
    skill_ctx = json.dumps(state.get("skill_context", []), indent=2)
    episodic_ctx = "\n".join(state.get("episodic_context", []))
    classification = state.get("classification", {})

    system = f"""You are a helpful, empathetic customer support agent.

Customer intent: {classification.get('intent', 'unknown')}
Urgency: {classification.get('urgency', 'medium')}
Customer sentiment: {classification.get('sentiment', 'neutral')}

Relevant knowledge base entries:
{skill_ctx}

Relevant past interactions:
{episodic_ctx}

Instructions:
- Be concise, warm, and professional.
- Use the available tools when you need to look up information.
- If the issue is complex or the customer is frustrated, escalate to a human.
- Always confirm the issue is resolved before ending.
- Never make up information — use tools to verify facts."""

    messages: list[BaseMessage] = [SystemMessage(content=system)]

    # Add working memory (conversation history)
    for msg in state.get("working_memory", []):
        if msg["role"] == "user":
            messages.append(HumanMessage(content=msg["content"]))
        else:
            messages.append(AIMessage(content=msg["content"]))

    messages.append(HumanMessage(content=state["user_input"]))

    # ReAct loop
    tool_map = {t.name: t for t in tools}
    thoughts = []
    max_iterations = 5

    for i in range(max_iterations):
        response = llm_with_tools.invoke(messages)
        messages.append(response)

        # No tool calls → final answer
        tool_calls = getattr(response, 'tool_calls', None)
        if not tool_calls:
            return {
                **state,
                "agent_response": response.content,
                "thoughts": thoughts,
                "iterations": i + 1,
            }

        # Execute tool calls
        for tc in tool_calls:
            tool_name = tc["name"]
            tool_args = tc["args"]
            thoughts.append(f"[Tool] {tool_name}({tool_args})")

            if tool_name in tool_map:
                tool_result = tool_map[tool_name].invoke(tool_args)
            else:
                tool_result = f"Tool '{tool_name}' not found."

            thoughts.append(f"[Observation] {tool_result}")

            from langchain_core.messages import ToolMessage
            messages.append(
                ToolMessage(content=str(tool_result), tool_call_id=tc["id"])
            )

    # Fallback after max iterations
    return {
        **state,
        "agent_response": "I've looked into your issue. Please let me know if you need further assistance.",
        "thoughts": thoughts,
        "iterations": max_iterations,
    }


# ── Node: Output guardrails ───────────────────────────────────────────────────

def output_guardrail_node(state: dict) -> dict:
    response = state.get("agent_response", "")
    result = check_output(response, state["user_input"])

    if not result.passed:
        # Soft failure: append disclaimer instead of blocking
        safe_response = response + "\n\n⚠️ Please verify critical information independently."
        return {**state, "final_response": safe_response, "output_flagged": True}

    return {
        **state,
        "final_response": result.redacted_text or response,
        "output_flagged": False,
    }


# ── Node: Memory update ───────────────────────────────────────────────────────

def memory_update_node(state: dict) -> dict:
    memory: AgentMemory = state["memory"]
    session_id = state["session_id"]

    # Update working memory
    memory.working.add("user", state["user_input"])
    memory.working.add("assistant", state.get("final_response", ""))

    # Store in episodic memory for future sessions
    memory.episodic.store(
        session_id=session_id,
        role="user",
        content=state["user_input"],
        metadata={"intent": state.get("classification", {}).get("intent", "other")},
    )
    memory.episodic.store(
        session_id=session_id,
        role="assistant",
        content=state.get("final_response", ""),
    )

    return state
