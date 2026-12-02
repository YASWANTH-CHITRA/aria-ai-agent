# tools/file_manager.py
# This tool lets the agent read and write files.
# The agent uses this to save its research findings and reports.

import os
from langchain_core.tools import tool

# All agent output files go into this folder
OUTPUTS_DIR = "outputs"
os.makedirs(OUTPUTS_DIR, exist_ok=True)


@tool
def write_file(filename: str, content: str) -> str:
    """
    Save content to a file in the outputs folder.
    
    Use this tool to save research findings, reports, summaries,
    or any text content that needs to be preserved.
    
    Args:
        filename: Name of the file (e.g. "python_overview.txt")
        content:  The text content to write into the file
    
    Returns:
        A confirmation message with the file path.
    """
    try:
        # Sanitize filename - remove dangerous characters
        safe_name = "".join(
            c for c in filename if c.isalnum() or c in "._- "
        ).strip()
        if not safe_name:
            safe_name = "output.txt"

        # Ensure .txt extension for plain text files
        if not any(safe_name.endswith(ext) for ext in [".txt", ".md", ".json", ".csv"]):
            safe_name += ".txt"

        filepath = os.path.join(OUTPUTS_DIR, safe_name)

        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)

        return f"✅ File saved successfully: {filepath} ({len(content)} characters)"

    except Exception as e:
        return f"❌ Failed to write file: {str(e)}"


@tool
def read_file(filename: str) -> str:
    """
    Read content from a file in the outputs folder.
    
    Use this tool to read previously saved files or check
    what has already been written.
    
    Args:
        filename: Name of the file to read (e.g. "python_overview.txt")
    
    Returns:
        The content of the file, or an error message if not found.
    """
    try:
        filepath = os.path.join(OUTPUTS_DIR, filename)

        if not os.path.exists(filepath):
            # List available files to help
            available = os.listdir(OUTPUTS_DIR)
            return (
                f"File not found: {filename}\n"
                f"Available files: {', '.join(available) if available else 'none'}"
            )

        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()

        return f"File content of '{filename}':\n\n{content}"

    except Exception as e:
        return f"❌ Failed to read file: {str(e)}"
