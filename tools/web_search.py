# tools/web_search.py
# This tool lets the agent search the web using DuckDuckGo.
# No API key needed! Completely free.

from duckduckgo_search import DDGS
from langchain_core.tools import tool


@tool
def web_search(query: str) -> str:
    """
    Search the web for information using DuckDuckGo.
    
    Use this tool whenever you need to find information online,
    research a topic, or get current facts about anything.
    
    Args:
        query: The search query string (e.g. "Python programming basics")
    
    Returns:
        A formatted string with top search results including titles,
        descriptions, and source URLs.
    """
    try:
        results = []
        # DDGS = DuckDuckGo Search client
        with DDGS() as ddgs:
            search_results = list(ddgs.text(query, max_results=5))

        if not search_results:
            return f"No results found for: {query}"

        # Format results clearly
        for i, result in enumerate(search_results, 1):
            title = result.get("title", "No title")
            body  = result.get("body", "No description")
            href  = result.get("href", "No URL")
            results.append(
                f"Result {i}:\n"
                f"  Title: {title}\n"
                f"  Summary: {body}\n"
                f"  Source: {href}"
            )

        return "\n\n".join(results)

    except Exception as e:
        return f"Search failed with error: {str(e)}. Please try a different query."
