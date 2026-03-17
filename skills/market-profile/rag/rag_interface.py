"""
RAG Integration Module for Market Profile Skill (Optimized)

This module provides a simple interface for the AI assistant to query
the Market Profile RAG database during analysis.

Uses BAAI/bge-large-en-v1.5 for maximum retrieval accuracy.

Usage (from code):
    from rag_interface import search_market_profile_docs

    results = search_market_profile_docs("What is a trend day?", n_results=3)
    for result in results:
        print(result['text'])

Author: Alex
"""

from pathlib import Path
from typing import Dict, List, Optional

SCRIPT_DIR = Path(__file__).parent
CHROMA_DB_DIR = SCRIPT_DIR / "chroma_db"

# BGE model configuration - must match setup_rag.py
BGE_MODEL_NAME = "BAAI/bge-large-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# Cache for model and collection to avoid reloading
_model = None
_collection = None


def _get_model():
    """Lazy load the BGE embedding model."""
    global _model
    if _model is None:
        import torch
        from sentence_transformers import SentenceTransformer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        _model = SentenceTransformer(BGE_MODEL_NAME, device=device)
    return _model


def _get_collection():
    """Lazy load the ChromaDB collection."""
    global _collection
    if _collection is None:
        import chromadb

        if not CHROMA_DB_DIR.exists():
            raise FileNotFoundError(
                f"RAG database not found at {CHROMA_DB_DIR}. Run setup_rag.py first."
            )
        client = chromadb.PersistentClient(path=str(CHROMA_DB_DIR))
        _collection = client.get_collection("market_profile_docs")
    return _collection


def search_market_profile_docs(
    query: str, n_results: int = 5, source_filter: Optional[str] = None
) -> List[Dict]:
    """
    Search the Market Profile document database.

    Args:
        query: Natural language search query
        n_results: Number of results to return (default: 5)
        source_filter: Optional filename to filter results (e.g., "Mind Over Markets")

    Returns:
        List of dictionaries containing:
            - text: The matched document chunk
            - source: Source filename
            - page: Page number (for PDFs)
            - similarity: Relevance score (0-1)

    Example:
        >>> results = search_market_profile_docs("trend day characteristics")
        >>> for r in results:
        ...     print(f"[{r['source']}] {r['text'][:100]}...")
    """
    model = _get_model()
    collection = _get_collection()

    # Generate query embedding with BGE instruction prefix
    query_with_prefix = BGE_QUERY_PREFIX + query
    query_embedding = model.encode([query_with_prefix]).tolist()

    # Build where filter if source_filter provided
    where_filter = None
    if source_filter:
        where_filter = {"source_file": {"$contains": source_filter}}

    # Search
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=n_results,
        where=where_filter,
        include=["documents", "metadatas", "distances"],
    )

    # Format results
    output = []
    for doc, metadata, distance in zip(
        results["documents"][0], results["metadatas"][0], results["distances"][0]
    ):
        output.append(
            {
                "text": doc,
                "source": metadata.get("source_file", "Unknown"),
                "page": metadata.get("page", "N/A"),
                "source_type": metadata.get("source_type", "unknown"),
                "similarity": round(1 - distance, 3),  # Convert distance to similarity
            }
        )

    return output


def get_context_for_analysis(query: str, max_tokens: int = 2000) -> str:
    """
    Get relevant context from the RAG database formatted for analysis.

    This function is designed to be called by the AI assistant when
    performing Market Profile analysis. It returns a formatted string
    containing relevant passages from the indexed documents.

    Args:
        query: The analysis question or context needed
        max_tokens: Approximate maximum tokens to return

    Returns:
        Formatted string with relevant context from documents
    """
    results = search_market_profile_docs(query, n_results=5)

    context_parts = ["## Relevant Reference Material\n"]
    current_length = 0
    char_limit = max_tokens * 4  # Approximate chars per token

    for result in results:
        if current_length > char_limit:
            break

        source = result["source"]
        page = result["page"]
        text = result["text"]

        entry = f"\n**From: {source}** (Page {page})\n{text}\n"
        context_parts.append(entry)
        current_length += len(entry)

    return "\n".join(context_parts)


def list_indexed_sources() -> List[Dict]:
    """
    List all sources that have been indexed in the RAG database.

    Returns:
        List of dictionaries with source information
    """
    collection = _get_collection()

    # Get all unique sources
    all_results = collection.get(include=["metadatas"])

    sources = {}
    for metadata in all_results["metadatas"]:
        source = metadata.get("source_file", "Unknown")
        source_type = metadata.get("source_type", "unknown")

        if source not in sources:
            sources[source] = {"source": source, "type": source_type, "chunk_count": 0}
        sources[source]["chunk_count"] += 1

    return list(sources.values())


# Quick test
if __name__ == "__main__":
    print("Testing RAG Interface...")
    print("\nIndexed Sources:")
    for source in list_indexed_sources():
        print(f"  - {source['source']} ({source['chunk_count']} chunks)")

    print("\n" + "=" * 60)
    query = "What is a trend day?"
    print(f"Test Query: {query}")
    print("=" * 60)

    results = search_market_profile_docs(query, n_results=2)
    for i, r in enumerate(results, 1):
        print(f"\n[{i}] Source: {r['source']} | Similarity: {r['similarity']:.0%}")
        print(f"    {r['text'][:200]}...")
