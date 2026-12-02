# main.py
# Entry point for ARIA — the Multi-Goal Task Planner Agent.
#
# How to run:
#   python main.py --goal "Research Python and write a learning roadmap"
#   python main.py  (interactive mode — prompts you for a goal)
#
# The agent will:
#   1. Break your goal into sub-tasks (Planner)
#   2. Execute each task using web search + file tools (Executor)
#   3. Check if done, loop if not (Checker)
#   4. Write a final summary report (outputs/final_summary.txt)
#   5. Save a full run log (logs/run_TIMESTAMP.json)

import argparse
import json
import os
import sys
import time
from datetime import datetime

# Rich library for beautiful terminal output
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.rule import Rule
from rich import print as rprint
from dotenv import load_dotenv

# Load .env configuration
load_dotenv()

# Create output directories
os.makedirs("outputs", exist_ok=True)
os.makedirs("logs", exist_ok=True)

# Rich console for formatted output
console = Console()


def check_ollama() -> bool:
    """Check if Ollama is running and the model is available."""
    import urllib.request
    try:
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        urllib.request.urlopen(f"{base_url}/api/tags", timeout=3)
        return True
    except Exception:
        return False


def run_agent(goal: str, model: str = None) -> dict:
    """
    Run the ARIA agent with a given goal.
    
    Args:
        goal:  The natural language goal for the agent
        model: Ollama model to use (default: llama3.2)
    
    Returns:
        The final agent state dictionary
    """
    model = model or os.getenv("OLLAMA_MODEL", "llama3.2")

    # ── Welcome Banner ────────────────────────────────────────────────
    console.print()
    console.print(Panel.fit(
        f"[bold cyan]🧠  ARIA — Autonomous Reasoning & Intelligence Agent[/bold cyan]\n"
        f"[dim]Multi-Goal Task Planner | Powered by {model} via Ollama[/dim]\n\n"
        f"[yellow]Goal:[/yellow] [white]{goal}[/white]",
        border_style="cyan",
        padding=(1, 2),
    ))

    # ── Ollama Check ──────────────────────────────────────────────────
    console.print("\n[dim]Checking Ollama connection...[/dim]", end=" ")
    if not check_ollama():
        console.print("[red]✗[/red]")
        console.print(Panel(
            "[red]❌ Ollama is not running![/red]\n\n"
            "To fix this:\n"
            "  1. Open a new terminal\n"
            "  2. Run: [bold]ollama serve[/bold]\n"
            "  3. Then run this script again\n\n"
            "Or make sure you have pulled the model:\n"
            "  [bold]ollama pull llama3.2[/bold]",
            border_style="red",
            title="Connection Error",
        ))
        sys.exit(1)
    console.print("[green]✓ Connected[/green]")

    # ── Import and create agent ───────────────────────────────────────
    console.print("[dim]Loading agent...[/dim]", end=" ")
    from agent.core import create_agent
    from agent.state import AgentState
    agent = create_agent(model)
    console.print("[green]✓ Ready[/green]")

    # ── Initial State ─────────────────────────────────────────────────
    initial_state: AgentState = {
        "goal": goal,
        "tasks": [],
        "current_task_index": 0,
        "results": {},
        "status": "planning",
        "output_files": [],
        "iterations": 0,
        "final_summary": "",
    }

    # ── Run the Agent ─────────────────────────────────────────────────
    console.print()
    console.print(Rule("[bold cyan]Agent Running[/bold cyan]", style="cyan"))
    start_time = time.time()

    try:
        final_state = agent.invoke(initial_state)
    except KeyboardInterrupt:
        console.print("\n[yellow]⚠️  Agent stopped by user.[/yellow]")
        sys.exit(0)
    except Exception as e:
        console.print(f"\n[red]❌ Agent error: {e}[/red]")
        raise

    elapsed = time.time() - start_time

    # ── Display Results ───────────────────────────────────────────────
    console.print()
    console.print(Rule("[bold green]Results[/bold green]", style="green"))

    # Final summary panel
    summary = final_state.get("final_summary", "Task completed.")
    console.print(Panel(
        f"[white]{summary}[/white]",
        border_style="green",
        title="[bold green]✅ Goal Achieved![/bold green]",
        padding=(1, 2),
    ))

    # Tasks completed table
    tasks = final_state.get("tasks", [])
    if tasks:
        table = Table(title="📋 Tasks Executed", border_style="blue", show_lines=True)
        table.add_column("#",    style="dim",    width=4)
        table.add_column("Task", style="white",  min_width=40)
        table.add_column("Status", style="green", width=10)
        for i, task in enumerate(tasks, 1):
            table.add_row(str(i), task[:80] + ("..." if len(task) > 80 else ""), "✅ Done")
        console.print(table)

    # Output files table
    output_files = list(set(final_state.get("output_files", [])))
    if output_files:
        console.print()
        file_table = Table(title="📂 Output Files Created", border_style="yellow")
        file_table.add_column("Filename",  style="cyan")
        file_table.add_column("Full Path", style="dim")
        for fname in output_files:
            file_table.add_row(fname, f"outputs/{fname}")
        # Always add final_summary.txt
        if "final_summary.txt" not in output_files:
            file_table.add_row("final_summary.txt", "outputs/final_summary.txt")
        console.print(file_table)

    # ── Save Run Log ──────────────────────────────────────────────────
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_log = {
        "run_id":        timestamp,
        "timestamp":     datetime.now().isoformat(),
        "goal":          goal,
        "model":         model,
        "tasks":         final_state.get("tasks", []),
        "task_results":  final_state.get("results", {}),
        "output_files":  output_files,
        "total_tasks":   len(tasks),
        "tasks_completed": final_state.get("current_task_index", 0),
        "iterations":    final_state.get("iterations", 0),
        "elapsed_seconds": round(elapsed, 2),
        "status":        final_state.get("status", "unknown"),
        "final_summary": final_state.get("final_summary", ""),
        "success":       final_state.get("status") == "done",
    }

    log_path = os.path.join("logs", f"run_{timestamp}.json")
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(run_log, f, indent=2, ensure_ascii=False)

    # ── Footer ────────────────────────────────────────────────────────
    console.print()
    console.print(f"[dim]📋 Run log saved → {log_path}[/dim]")
    console.print(f"[dim]⏱️  Total time  → {elapsed:.1f} seconds[/dim]")
    console.print(f"[dim]🔁 Iterations  → {final_state.get('iterations', 0)}[/dim]")
    console.print()

    return final_state


def interactive_mode(model: str):
    """Run the agent in interactive mode — repeatedly prompt for goals."""
    console.print(Panel.fit(
        "[bold cyan]🧠 ARIA — Interactive Mode[/bold cyan]\n"
        "[dim]Type your goal and press Enter. Type 'quit' to exit.[/dim]",
        border_style="cyan",
    ))

    while True:
        console.print()
        try:
            goal = console.input("[bold yellow]Enter goal:[/bold yellow] ").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye![/dim]")
            break

        if not goal:
            console.print("[dim]Please enter a goal.[/dim]")
            continue

        if goal.lower() in ("quit", "exit", "q", "bye"):
            console.print("[dim]Goodbye![/dim]")
            break

        run_agent(goal, model)
        console.print(Rule(style="dim"))


def main():
    parser = argparse.ArgumentParser(
        description="ARIA — Autonomous Multi-Goal Task Planner Agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --goal "Research Python and write a learning roadmap"
  python main.py --goal "Compare React vs Vue and save a comparison report"
  python main.py --goal "Find top 5 AI tools in 2025 and create a summary"
  python main.py  (interactive mode)
        """,
    )
    parser.add_argument(
        "--goal", "-g",
        type=str,
        help="The goal for the agent to achieve (wrap in quotes)",
    )
    parser.add_argument(
        "--model", "-m",
        type=str,
        default=None,
        help="Ollama model to use (default: llama3.2)",
    )
    args = parser.parse_args()

    if args.goal:
        run_agent(args.goal, args.model)
    else:
        interactive_mode(args.model or os.getenv("OLLAMA_MODEL", "llama3.2"))


if __name__ == "__main__":
    main()
