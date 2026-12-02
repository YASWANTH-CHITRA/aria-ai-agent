# agent/checker.py
# NODE 3: CHECKER
# This node runs after every task execution.
# It checks: "Are all tasks done?" 
#   → If YES: writes the final summary and ends.
#   → If NO:  signals the graph to loop back to the Executor.

import os
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage
from agent.state import AgentState
from tools.file_manager import write_file


def create_checker_node(model: str = "llama3.2"):
    """
    Creates and returns the checker node function.
    
    The checker:
    1. Looks at current_task_index vs total tasks
    2. If more tasks remain → returns status="executing" (loop continues)
    3. If all tasks done → asks LLM to write final summary → status="done"
    """

    llm = ChatOllama(
        model=model,
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0.1,
    )

    def checker_node(state: AgentState) -> dict:
        """
        Decides whether to continue executing tasks or finish.
        If finished, generates and saves the final summary.
        """

        task_idx    = state["current_task_index"]
        total_tasks = len(state["tasks"])

        print("\n" + "."*60)
        print(f"🔍  NODE 3: CHECKER — Progress: {task_idx}/{total_tasks} tasks done")

        # ── CASE 1: All tasks completed ──────────────────────────────
        if task_idx >= total_tasks:
            print("    ✅ All tasks complete! Generating final summary...")

            # Build a text summary of all task results for the LLM
            results_text = "\n".join([
                f"Task {k.replace('task_', '')}: {v}"
                for k, v in state.get("results", {}).items()
            ])

            tasks_text = "\n".join([
                f"{i+1}. {t}"
                for i, t in enumerate(state.get("tasks", []))
            ])

            # Ask LLM to write a professional final summary
            summary_response = llm.invoke([
                SystemMessage(content="""You are a professional report writer.
Write a clear, concise final summary of everything the agent accomplished.
Format it nicely with sections. Be specific about what was achieved."""),
                HumanMessage(content=f"""
Original Goal: {state['goal']}

Sub-tasks that were executed:
{tasks_text}

Results from each task:
{results_text}

Output files created: {', '.join(state.get('output_files', [])) or 'None listed'}

Write a professional final summary report."""),
            ])

            final_summary = summary_response.content

            # Save the final summary to a file
            report_content = (
                f"ARIA AGENT — FINAL REPORT\n"
                f"{'='*60}\n\n"
                f"GOAL:\n{state['goal']}\n\n"
                f"{'='*60}\n\n"
                f"TASKS EXECUTED:\n{tasks_text}\n\n"
                f"{'='*60}\n\n"
                f"FINAL SUMMARY:\n{final_summary}\n\n"
                f"{'='*60}\n\n"
                f"OUTPUT FILES CREATED:\n"
                + "\n".join(f"  - outputs/{f}" for f in state.get("output_files", []))
            )

            write_file.invoke({
                "filename": "final_summary.txt",
                "content": report_content,
            })

            print(f"    📄 Final summary saved to outputs/final_summary.txt")
            print("."*60)

            return {
                "status": "done",
                "final_summary": final_summary,
            }

        # ── CASE 2: More tasks remain ─────────────────────────────────
        else:
            next_task = state["tasks"][task_idx]
            print(f"    ➡️  Next task: {next_task[:70]}...")
            print("."*60)

            return {
                "status": "executing",
            }

    return checker_node


def route_decision(state: AgentState) -> str:
    """
    Routing function for LangGraph conditional edges.
    
    Called after every checker_node run.
    Returns:
        "continue" → go back to executor (more tasks to do)
        "done"     → end the graph (all tasks finished)
    """
    max_iterations = int(os.getenv("MAX_ITERATIONS", "25"))

    # Safety: stop if too many iterations
    if state.get("iterations", 0) >= max_iterations:
        print(f"\n⚠️  Safety limit reached ({max_iterations} iterations). Stopping.")
        return "done"

    if state.get("status") == "done":
        return "done"

    if state.get("current_task_index", 0) >= len(state.get("tasks", [])):
        return "done"

    return "continue"
