# tools/calculator.py
# This tool lets the agent do math calculations safely.
# Used when the agent needs to compute numbers, percentages, etc.

import math
from langchain_core.tools import tool


@tool
def calculator(expression: str) -> str:
    """
    Evaluate a mathematical expression and return the result.
    
    Use this tool for any arithmetic or math calculations needed
    during task execution (e.g. costs, percentages, statistics).
    
    Args:
        expression: A math expression as a string.
                    Examples: "2 + 2", "100 * 0.15", "sqrt(144)"
    
    Returns:
        The calculated result or an error message.
    """
    try:
        # Only allow safe math operations (no system calls, imports, etc.)
        allowed_names = {
            # Basic math functions
            "abs": abs, "round": round,
            "min": min,  "max": max,
            "sum": sum,  "pow": pow,
            # Math module functions
            "sqrt": math.sqrt,   "ceil": math.ceil,
            "floor": math.floor, "log": math.log,
            "log10": math.log10, "pi": math.pi,
            "sin": math.sin,     "cos": math.cos,
            "tan": math.tan,     "exp": math.exp,
        }

        # Evaluate the expression safely
        result = eval(expression, {"__builtins__": {}}, allowed_names)
        return f"Result: {expression} = {result}"

    except ZeroDivisionError:
        return "Error: Division by zero."
    except Exception as e:
        return f"Calculation error for '{expression}': {str(e)}"
