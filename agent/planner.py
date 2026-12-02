# agent/planner.py
# NODE 1: PLANNER
# This is the first node in the agent loop.
# It reads the user's goal and uses the LLM to break it into sub-tasks.
# No tools are used here — just pure LLM reasoning.

import re
import os
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage
from agent.state import AgentState


def create_planner_node(model: str = "llama3.2"):
    """
    Creates and returns the planner node function.
    
    The planner:
    1. Reads the user's goal
    2. Uses the LLM to think about how to achieve it
    3. Breaks it into 3-5 specific, executable sub-tasks
    4. Returns the updated state with tasks list
    """

    # Connect to Ollama running locally on your computer
    llm = ChatOllama(
        model=model,
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0.1,  # Low temperature = more focused, consistent output
    )

    def planner_node(state: AgentState) -> dict:
        """
        Breaks the user's goal into actionable sub-tasks using LLM reasoning.
        This function is called once at the start of every agent run.
        """

        print("\n" + "="*60)
        print("🧠  NODE 1: PLANNER — Breaking goal into sub-tasks...")
        print(f"    Goal: {state['goal']}")
        print("="*60)

        # This prompt tells the LLM exactly how to plan tasks
        system_prompt = """You are an expert autonomous task planner.

Your job: Take a complex goal and break it into 3-5 specific, actionable sub-tasks.

Rules for creating tasks:
1. Each task must be clear and specific
2. Research tasks must include: "Search the web for [specific query] and write findings to [filename].txt"
3. Writing tasks must include: "Compile all findings and write a final report to [filename].txt"
4. Tasks must be in logical order (research first, then write)
5. Use simple, direct language

Output format - return ONLY a numbered list, nothing else:
1. [First task description]
2. [Second task description]
3. [Third task description]"""

        human_prompt = f"Break this goal into 3-5 sub-tasks:\n\nGoal: {state['goal']}"

        # Call the LLM to generate the task plan
        response = llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=human_prompt),
        ])

        # Parse the numbered list from the LLM response
        tasks = []
        for line in response.content.strip().split("\n"):
            line = line.strip()
            # Match lines starting with a number like "1." or "1)"
            match = re.match(r"^(\d+)[.)]\s+(.+)", line)
            if match:
                task_text = match.group(2).strip()
                if task_text:
                    tasks.append(task_text)

        # Safety fallback: if LLM gave weird output, create basic tasks
        if len(tasks) < 2:
            goal = state["goal"]
            tasks = [
                f"Search the web for information about: {goal}. Write findings to research_findings.txt",
                f"Search the web for more details and examples about: {goal}. Write to details.txt",
                f"Compile all research into a final comprehensive report. Write to final_report.txt",
            ]
            print("    ⚠️  Used fallback task plan (LLM output was unclear)")

        # Show the plan
        print(f"\n    📋 Created {len(tasks)} tasks:")
        for i, task in enumerate(tasks, 1):
            print(f"       {i}. {task}")

        # Return updated state
        return {
            "tasks": tasks,
            "current_task_index": 0,
            "results": {},
            "status": "executing",
            "output_files": [],
            "iterations": 0,
            "final_summary": "",
        }

    return planner_node
