"""
RAG Query Script for Market Profile Resources (Optimized)

Query the indexed Market Profile documents using semantic search.
Uses BAAI/bge-large-en-v1.5 for maximum retrieval accuracy.

Usage:
    python query_rag.py "What is a trend day?"
    python query_rag.py "How to identify OTF activity?" --results 5

Author: Antigravity Assistant
"""

import argparse
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent
CHROMA_DB_DIR = SCRIPT_DIR / "chroma_db"

# BGE model configuration - must match setup_rag.py
BGE_MODEL_NAME = "BAAI/bge-large-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# Cache for model
_model = None


def _get_model():
    """Lazy load the embedding model."""
    global _model
    if _model is None:
        import torch
        from sentence_transformers import SentenceTransformer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading {BGE_MODEL_NAME} on {device.upper()}...")
        _model = SentenceTransformer(BGE_MODEL_NAME, device=device)
    return _model


def query_rag(query: str, n_results: int = 3, show_source: bool = True) -> list:
    """
    Query the RAG database and return relevant chunks.

    Args:
        query: The search query
        n_results: Number of results to return
        show_source: Whether to include source metadata

    Returns:
        List of (document_text, metadata, distance) tuples
    """
    import chromadb

    # Check if database exists
    if not CHROMA_DB_DIR.exists():
        print("Error: RAG database not found. Run setup_rag.py first.")
        sys.exit(1)

    # Load model and database
    model = _get_model()
    client = chromadb.PersistentClient(path=str(CHROMA_DB_DIR))

    try:
        collection = client.get_collection("market_profile_docs")
    except Exception as e:
        print(f"Error: Could not load collection. Run setup_rag.py first.\n{e}")
        sys.exit(1)

    # Generate query embedding with BGE instruction prefix
    query_with_prefix = BGE_QUERY_PREFIX + query
    query_embedding = model.encode([query_with_prefix]).tolist()

    # Search
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=n_results,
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
                "similarity": 1 - distance,  # Convert distance to similarity
            }
        )

    return output


def format_results(results: list, show_full: bool = False) -> str:
    """Format results for display."""
    output = []

    for i, result in enumerate(results, 1):
        output.append(f"\n{'=' * 60}")
        output.append(f"Result {i} | Source: {result['source']} | Page: {result['page']}")
        output.append(f"Similarity: {result['similarity']:.2%}")
        output.append("-" * 60)

        text = result["text"]
        if not show_full and len(text) > 500:
            text = text[:500] + "..."
        output.append(text)

    return "\n".join(output)


def main():
    parser = argparse.ArgumentParser(description="Query Market Profile RAG database")
    parser.add_argument("query", type=str, help="Your search query")
    parser.add_argument(
        "--results",
        "-n",
        type=int,
        default=3,
        help="Number of results to return (default: 3)",
    )
    parser.add_argument(
        "--full", "-f", action="store_true", help="Show full text (not truncated)"
    )

    args = parser.parse_args()

    print(f"\nSearching for: {args.query}")
    print("=" * 60)

    results = query_rag(args.query, n_results=args.results)
    print(format_results(results, show_full=args.full))

    print(f"\n{'=' * 60}")
    print(f"Found {len(results)} relevant passages")


if __name__ == "__main__":
    main()
