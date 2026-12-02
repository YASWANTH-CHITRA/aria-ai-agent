# agent/core.py
# This file wires all 3 nodes together into a LangGraph StateGraph.
# This IS the agent — it defines how nodes connect and how the loop works.
#
# Flow:
#   START → planner → executor → checker → (loop back to executor OR end)
#
#   Visualized:
#   [START]
#      │
#      ▼
#   [PLANNER]  ← Runs once, breaks goal into tasks
#      │
#      ▼
#   [EXECUTOR] ← Runs task N using tools
#      │
#      ▼
#   [CHECKER]  ← Are all tasks done?
#      │
#   ┌──┴──────────────────┐
#   │ No (more tasks)     │ Yes (all done)
#   ▼                     ▼
# [EXECUTOR]           [END]
# (next task)

import os
from langgraph.graph import StateGraph, END
from agent.state import AgentState
from agent.planner import create_planner_node
from agent.executor import create_executor_node
from agent.checker import create_checker_node, route_decision


def create_agent(model: str = None):
    """
    Builds and compiles the ARIA agent as a LangGraph StateGraph.
    
    Args:
        model: The Ollama model name to use (default from .env or "llama3.2")
    
    Returns:
        A compiled LangGraph agent ready to invoke.
    """

    # Use model from argument, then .env, then default
    model = model or os.getenv("OLLAMA_MODEL", "llama3.2")

    # ── Step 1: Create the 3 node functions ───────────────────────────
    planner_node  = create_planner_node(model)
    executor_node = create_executor_node(model)
    checker_node  = create_checker_node(model)

    # ── Step 2: Create the StateGraph ─────────────────────────────────
    # StateGraph manages the flow of AgentState between nodes.
    graph = StateGraph(AgentState)

    # ── Step 3: Register the nodes ────────────────────────────────────
    graph.add_node("planner",  planner_node)
    graph.add_node("executor", executor_node)
    graph.add_node("checker",  checker_node)

    # ── Step 4: Define the edges (connections between nodes) ──────────

    # Always start at the planner
    graph.set_entry_point("planner")

    # Planner always goes to executor
    graph.add_edge("planner", "executor")

    # Executor always goes to checker
    graph.add_edge("executor", "checker")

    # Checker uses route_decision() to decide what happens next:
    # "continue" → go back to executor (run next task)
    # "done"     → end the graph
    graph.add_conditional_edges(
        source="checker",
        path=route_decision,
        path_map={
            "continue": "executor",
            "done": END,
        },
    )

    # ── Step 5: Compile and return ────────────────────────────────────
    # compile() turns the graph definition into a runnable agent
    compiled_agent = graph.compile()

    return compiled_agent
