"""
Unified RAG Query Interface for Market Profile (Optimized)

Combines text-based and vision-based search for comprehensive document retrieval.
- Text search: Uses BAAI/bge-large-en-v1.5 for maximum accuracy
- Vision search: Good for charts, diagrams, profile shapes

Usage:
    python query_unified.py "What is a trend day?"              # Text search
    python query_unified.py "trend day chart" --mode vision    # Vision search
    python query_unified.py "trend day" --mode hybrid          # Both

Author: Antigravity Assistant
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List

SCRIPT_DIR = Path(__file__).parent
TEXT_DB_DIR = SCRIPT_DIR / "chroma_db"
VISION_DB_DIR = SCRIPT_DIR / "chroma_db_vision"

# BGE model configuration - must match setup_rag.py
BGE_MODEL_NAME = "BAAI/bge-large-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# ColQwen2 cache on fast SSD
# Model cache: uses standard HuggingFace cache dir, portable across all OSes
COLQWEN2_CACHE_DIR = Path.home() / ".cache" / "huggingface" / "colqwen2"

# Cache for text model
_text_model = None


def _get_text_model():
    """Lazy load the BGE embedding model."""
    global _text_model
    if _text_model is None:
        import torch
        from sentence_transformers import SentenceTransformer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        _text_model = SentenceTransformer(BGE_MODEL_NAME, device=device)
    return _text_model


def query_text_rag(query: str, n_results: int = 5) -> List[Dict]:
    """Query the text-based RAG database using BGE-Large."""
    import chromadb

    if not TEXT_DB_DIR.exists():
        return []

    try:
        model = _get_text_model()
        client = chromadb.PersistentClient(path=str(TEXT_DB_DIR))
        collection = client.get_collection("market_profile_docs")

        # Apply BGE query prefix for better retrieval
        query_with_prefix = BGE_QUERY_PREFIX + query
        query_embedding = model.encode([query_with_prefix]).tolist()

        results = collection.query(
            query_embeddings=query_embedding,
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        output = []
        for doc, metadata, distance in zip(
            results["documents"][0], results["metadatas"][0], results["distances"][0]
        ):
            output.append(
                {
                    "type": "text",
                    "content": doc,
                    "source": metadata.get("source_file", "Unknown"),
                    "page": metadata.get("page", "N/A"),
                    "similarity": round(1 - distance, 3),
                }
            )
        return output
    except Exception as e:
        print(f"Text search error: {e}")
        return []


def query_vision_rag(query: str, n_results: int = 5) -> List[Dict]:
    """Query the vision-based RAG database using ColQwen2."""
    import chromadb

    if not VISION_DB_DIR.exists():
        return []

    try:
        import torch
        from colpali_engine.models import ColQwen2, ColQwen2Processor

        device = "cuda" if torch.cuda.is_available() else "cpu"

        model = ColQwen2.from_pretrained(
            "vidore/colqwen2-v1.0",
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            device_map=device,
            cache_dir=str(COLQWEN2_CACHE_DIR),
        )
        processor = ColQwen2Processor.from_pretrained(
            "vidore/colqwen2-v1.0",
            cache_dir=str(COLQWEN2_CACHE_DIR),
        )

        # Generate query embedding
        with torch.no_grad():
            batch_inputs = processor.process_queries([query])
            batch_inputs = {k: v.to(device) for k, v in batch_inputs.items()}

            outputs = model(**batch_inputs)

            # Handle tensor output (ColQwen2 returns tensor directly)
            if isinstance(outputs, torch.Tensor):
                if outputs.dim() == 3:
                    query_embedding = outputs.mean(dim=1).cpu().numpy().tolist()[0]
                else:
                    query_embedding = outputs.cpu().numpy().tolist()[0]
            elif hasattr(outputs, "embeddings"):
                query_embedding = outputs.embeddings.cpu().numpy().tolist()[0]
            else:
                val = outputs[0] if isinstance(outputs, tuple) else outputs
                if hasattr(val, "cpu"):
                    query_embedding = val.cpu().numpy().tolist()[0]
                else:
                    query_embedding = val[0] if isinstance(val, list) else val

        client = chromadb.PersistentClient(path=str(VISION_DB_DIR))
        collection = client.get_collection("market_profile_vision")

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        output = []
        for doc, metadata, distance in zip(
            results["documents"][0], results["metadatas"][0], results["distances"][0]
        ):
            output.append(
                {
                    "type": "vision",
                    "content": doc,
                    "source": metadata.get("source_file", "Unknown"),
                    "page": metadata.get("page_number", "N/A"),
                    "image_path": metadata.get("image_path", ""),
                    "similarity": round(1 - distance, 3),
                }
            )
        return output
    except ImportError:
        print("Vision RAG requires: pip install colpali-engine")
        return []
    except Exception as e:
        print(f"Vision search error: {e}")
        return []


def query_hybrid(query: str, n_results: int = 5) -> List[Dict]:
    """
    Query both text and vision databases, merge and rank results.
    """
    text_results = query_text_rag(query, n_results)
    vision_results = query_vision_rag(query, n_results)

    # Combine and sort by similarity
    all_results = text_results + vision_results
    all_results.sort(key=lambda x: x["similarity"], reverse=True)

    return all_results[: n_results * 2]  # Return top results from both


def format_results(results: List[Dict], verbose: bool = False) -> str:
    """Format results for display."""
    if not results:
        return "No results found."

    lines = []

    for i, result in enumerate(results, 1):
        result_type = result.get("type", "unknown").upper()
        similarity = result.get("similarity", 0)
        source = result.get("source", "Unknown")
        page = result.get("page", "N/A")

        lines.append(f"\n{'=' * 60}")
        lines.append(f"[{result_type}] Result {i} | Similarity: {similarity:.1%}")
        lines.append(f"Source: {source} | Page: {page}")

        if result_type == "VISION":
            image_path = result.get("image_path", "")
            if image_path:
                lines.append(f"Image: {image_path}")

        lines.append("-" * 60)

        content = result.get("content", "")
        if verbose or result_type == "VISION":
            lines.append(content)
        else:
            # Truncate text content
            if len(content) > 300:
                content = content[:300] + "..."
            lines.append(content)

    return "\n".join(lines)


def get_context_for_analysis(query: str, max_results: int = 5) -> str:
    """
    Get formatted context for AI analysis.
    Called by the AI assistant during Market Profile analysis.
    """
    results = query_hybrid(query, max_results)

    if not results:
        return "No relevant context found in the knowledge base."

    context_parts = ["## Retrieved Context from Knowledge Base\n"]

    for result in results:
        source = result.get("source", "Unknown")
        page = result.get("page", "N/A")
        content = result.get("content", "")
        result_type = result.get("type", "text")

        if result_type == "text":
            context_parts.append(f"\n**From {source} (Page {page}):**\n{content}\n")
        else:
            context_parts.append(
                f"\n**[Image] {source} (Page {page})** - See image for visual reference\n"
            )

    return "\n".join(context_parts)


def main():
    parser = argparse.ArgumentParser(
        description="Query Market Profile RAG (Text + Vision)"
    )
    parser.add_argument("query", type=str, help="Your search query")
    parser.add_argument(
        "--mode",
        "-m",
        choices=["text", "vision", "hybrid"],
        default="text",
        help="Search mode (default: text)",
    )
    parser.add_argument(
        "--results", "-n", type=int, default=5, help="Number of results (default: 5)"
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="Show full content")

    args = parser.parse_args()

    print(f"\n🔍 Query: {args.query}")
    print(f"📚 Mode: {args.mode}")
    print("=" * 60)

    # Check database availability
    text_available = TEXT_DB_DIR.exists()
    vision_available = VISION_DB_DIR.exists()

    print(f"Text DB: {'✓ Available' if text_available else '✗ Not found'}")
    print(f"Vision DB: {'✓ Available' if vision_available else '✗ Not found'}")

    if args.mode == "text":
        if not text_available:
            print("\n❌ Text database not found. Run setup_rag.py first.")
            sys.exit(1)
        results = query_text_rag(args.query, args.results)

    elif args.mode == "vision":
        if not vision_available:
            print("\n❌ Vision database not found. Run setup_rag_vision.py first.")
            sys.exit(1)
        results = query_vision_rag(args.query, args.results)

    else:  # hybrid
        results = query_hybrid(args.query, args.results)

    print(format_results(results, verbose=args.verbose))

    print(f"\n{'=' * 60}")
    print(f"Found {len(results)} results")


if __name__ == "__main__":
    main()
