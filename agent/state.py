# agent/state.py
# Defines what the agent remembers at every step of its operation.
# Think of this as the agent's "brain state" - everything it knows right now.

from typing import TypedDict, List, Dict


class AgentState(TypedDict):
    """
    The complete state of the ARIA agent at any point in time.
    
    LangGraph passes this state between all three nodes:
    Planner → Executor → Checker → (loop back or done)
    """

    goal: str
    # The original goal given by the user.
    # Example: "Research Python and write a learning roadmap"

    tasks: List[str]
    # Sub-tasks created by the Planner node.
    # Example: ["Search for Python overview", "Write roadmap to file", ...]

    current_task_index: int
    # Which task we are currently working on (0-based index).
    # Increments by 1 after each task is completed.

    results: Dict[str, str]
    # Dictionary storing the result/summary of each completed task.
    # Example: {"task_1": "Found Python info...", "task_2": "File written..."}

    status: str
    # Current status of the agent.
    # Values: "planning" → "executing" → "checking" → "done"

    output_files: List[str]
    # List of filenames the agent has written to the outputs/ folder.
    # Example: ["python_overview.txt", "learning_roadmap.txt"]

    iterations: int
    # Safety counter — stops the agent if it loops too many times.

    final_summary: str
    # The agent's final report combining all task results.
    # Written to outputs/final_summary.txt at the end.
