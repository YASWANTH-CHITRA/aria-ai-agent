# agent/executor.py
# NODE 2: EXECUTOR
# This is the most important node — it actually DOES the work.
# The LLM decides which tool to use, calls it, sees the result,
# and keeps going until the current task is complete.

import os
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage, AIMessage
from agent.state import AgentState
from tools.web_search import web_search
from tools.file_manager import write_file, read_file
from tools.calculator import calculator

# All tools the agent can use
TOOLS = [web_search, write_file, read_file, calculator]
TOOLS_BY_NAME = {tool.name: tool for tool in TOOLS}

MAX_TOOL_CALLS = int(os.getenv("MAX_TOOL_CALLS", "6"))


def create_executor_node(model: str = "llama3.2"):
    """
    Creates and returns the executor node function.
    
    The executor:
    1. Reads the current task from state
    2. Uses LLM + tools to execute that task
    3. The LLM decides which tools to call (web_search, write_file, etc.)
    4. Keeps looping until the task is done or max tool calls reached
    5. Saves the result and increments the task counter
    """

    llm = ChatOllama(
        model=model,
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0.1,
    )

    # Bind tools to the LLM so it knows what tools are available
    llm_with_tools = llm.bind_tools(TOOLS)

    def executor_node(state: AgentState) -> dict:
        """
        Executes the current task using LLM reasoning and tool calls.
        This node runs once per task, looping internally for tool calls.
        """

        task_idx   = state["current_task_index"]
        task       = state["tasks"][task_idx]
        iterations = state.get("iterations", 0) + 1

        print("\n" + "-"*60)
        print(f"⚡  NODE 2: EXECUTOR — Task {task_idx + 1}/{len(state['tasks'])}")
        print(f"    Task: {task}")
        print("-"*60)

        # Build the conversation for this task
        messages = [
            SystemMessage(content=f"""You are an autonomous AI agent executing a specific task.

You have these tools available:
- web_search(query): Search DuckDuckGo for real-time information
- write_file(filename, content): Save content to a file (always save research findings!)
- read_file(filename): Read a previously saved file
- calculator(expression): Evaluate math expressions

Important rules:
1. Always use web_search to find information before writing
2. Always save your findings to a file using write_file
3. Be thorough — search multiple times if needed
4. When done, say exactly: TASK COMPLETE: [one sentence summary of what you did]

Overall goal context: {state['goal']}"""),
            HumanMessage(content=f"Execute this task completely:\n\n{task}"),
        ]

        result_summary = f"Task {task_idx + 1} executed."
        output_files   = list(state.get("output_files", []))

        # Tool execution loop — LLM calls tools until task is done
        for step in range(MAX_TOOL_CALLS):
            response = llm_with_tools.invoke(messages)
            messages.append(response)

            # Check if LLM decided to stop calling tools
            tool_calls = getattr(response, "tool_calls", []) or []

            if not tool_calls:
                # LLM gave a final text response — task is complete
                result_summary = response.content
                print(f"\n    ✅ Task complete: {result_summary[:100]}...")
                break

            # Execute each tool the LLM requested
            for tool_call in tool_calls:
                tool_name = tool_call.get("name", "")
                tool_args = tool_call.get("args", {})
                tool_id   = tool_call.get("id", f"call_{step}")

                print(f"\n    🔧 Tool called: {tool_name}")
                # Show first argument value as preview
                if tool_args:
                    first_val = str(list(tool_args.values())[0])[:80]
                    print(f"       Args: {first_val}...")

                # Execute the tool
                if tool_name in TOOLS_BY_NAME:
                    try:
                        tool_result = TOOLS_BY_NAME[tool_name].invoke(tool_args)
                        # Track files written by agent
                        if tool_name == "write_file":
                            fname = tool_args.get("filename", "")
                            if fname and fname not in output_files:
                                output_files.append(fname)
                    except Exception as e:
                        tool_result = f"Tool error: {str(e)}"
                else:
                    tool_result = f"Unknown tool: {tool_name}"

                # Show result preview
                preview = str(tool_result)[:150]
                print(f"       Result: {preview}...")

                # Add tool result back to conversation
                messages.append(ToolMessage(
                    content=str(tool_result),
                    tool_call_id=tool_id,
                ))

        # Save this task's result
        new_results = dict(state.get("results", {}))
        new_results[f"task_{task_idx + 1}"] = result_summary

        return {
            "results": new_results,
            "current_task_index": task_idx + 1,
            "status": "checking",
            "iterations": iterations,
            "output_files": output_files,
        }

    return executor_node
