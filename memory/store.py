# memory/store.py
# This gives ARIA a long-term memory using ChromaDB (a local vector database).
# The agent stores what it has learned and can recall relevant past knowledge.
#
# Think of it like a notepad — the agent writes important things down
# and can look them up later when working on related tasks.

import os

# Try to import ChromaDB — it's optional, agent works without it
try:
    import chromadb
    CHROMADB_AVAILABLE = True
except ImportError:
    CHROMADB_AVAILABLE = False


class AgentMemory:
    """
    Long-term memory for the ARIA agent using ChromaDB.
    
    Stores task results as vector embeddings so the agent can
    retrieve relevant past knowledge when working on new tasks.
    
    If ChromaDB is not installed, falls back to simple in-memory dict.
    """

    def __init__(self, collection_name: str = "aria_memory"):
        self.collection_name = collection_name
        self._fallback_store: dict = {}  # Simple dict fallback

        if CHROMADB_AVAILABLE:
            try:
                # Store the database in a local folder
                self.client = chromadb.PersistentClient(path="./memory_store")
                self.collection = self.client.get_or_create_collection(
                    name=collection_name,
                    metadata={"description": "ARIA agent long-term memory"},
                )
                self._use_chromadb = True
                print("    💾 Memory: ChromaDB loaded")
            except Exception as e:
                self._use_chromadb = False
                print(f"    💾 Memory: ChromaDB failed ({e}), using in-memory store")
        else:
            self._use_chromadb = False
            print("    💾 Memory: Using simple in-memory store (install chromadb for persistence)")

    def remember(self, key: str, content: str, metadata: dict = None) -> None:
        """
        Store a piece of knowledge in memory.
        
        Args:
            key:      Unique identifier for this memory (e.g. "task_1_result")
            content:  The text content to remember
            metadata: Optional extra info (e.g. {"goal": "...", "task": "..."})
        """
        if self._use_chromadb:
            try:
                self.collection.upsert(
                    documents=[content],
                    metadatas=[metadata or {"key": key}],
                    ids=[key],
                )
            except Exception:
                self._fallback_store[key] = content
        else:
            self._fallback_store[key] = content

    def recall(self, query: str, n_results: int = 3) -> list:
        """
        Retrieve memories relevant to a query.
        
        Args:
            query:     What you're looking for (natural language)
            n_results: How many memories to return
        
        Returns:
            List of relevant memory strings
        """
        if self._use_chromadb:
            try:
                count = self.collection.count()
                if count == 0:
                    return []
                results = self.collection.query(
                    query_texts=[query],
                    n_results=min(n_results, count),
                )
                return results.get("documents", [[]])[0]
            except Exception:
                return list(self._fallback_store.values())[:n_results]
        else:
            # Simple keyword matching for fallback
            relevant = []
            query_lower = query.lower()
            for content in self._fallback_store.values():
                if any(word in content.lower() for word in query_lower.split()):
                    relevant.append(content)
            return relevant[:n_results]

    def clear(self) -> None:
        """Clear all stored memories."""
        if self._use_chromadb:
            try:
                self.client.delete_collection(self.collection_name)
                self.collection = self.client.get_or_create_collection(self.collection_name)
            except Exception:
                pass
        self._fallback_store.clear()


# Global memory instance — shared across the agent session
agent_memory = AgentMemory()
