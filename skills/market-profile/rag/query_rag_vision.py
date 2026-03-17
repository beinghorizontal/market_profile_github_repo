"""
Vision RAG Query Script for Market Profile Documents

Query your Market Profile documents using visual understanding.
Can find specific charts, diagrams, and profile shapes.

Usage:
    python query_rag_vision.py "trend day chart"
    python query_rag_vision.py "P-shape profile example" --results 5

Author: Antigravity Assistant
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List

SCRIPT_DIR = Path(__file__).parent
CHROMA_DB_DIR = SCRIPT_DIR / "chroma_db_vision"
PAGE_IMAGES_DIR = SCRIPT_DIR / "page_images"

# Custom cache directory on fast SSD for faster model loading
# Model cache: uses standard HuggingFace cache dir, portable across all OSes
COLQWEN2_CACHE_DIR = Path.home() / ".cache" / "huggingface" / "colqwen2"

# Cache for model
_model = None
_processor = None


def load_model():
    """Lazy load the ColQwen2 model from SSD cache."""
    global _model, _processor

    if _model is None:
        import torch
        from colpali_engine.models import ColQwen2, ColQwen2Processor

        print(f"Loading ColQwen2 model from {COLQWEN2_CACHE_DIR}...")
        device = "cuda" if torch.cuda.is_available() else "cpu"

        _model = ColQwen2.from_pretrained(
            "vidore/colqwen2-v1.0",
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            device_map=device,
            cache_dir=str(COLQWEN2_CACHE_DIR),
        )
        _processor = ColQwen2Processor.from_pretrained(
            "vidore/colqwen2-v1.0",
            cache_dir=str(COLQWEN2_CACHE_DIR),
        )
        print(f"✓ Model loaded on {device}")

    return _model, _processor


def embed_query(query: str) -> List[float]:
    """Generate embedding for a text query."""
    import torch

    model, processor = load_model()

    with torch.no_grad():
        # Use process_queries for text queries
        batch_inputs = processor.process_queries([query])

        device = next(model.parameters()).device
        batch_inputs = {k: v.to(device) for k, v in batch_inputs.items()}

        outputs = model(**batch_inputs)

        # Handle tensor output (ColQwen2 returns tensor directly)
        if isinstance(outputs, torch.Tensor):
            if outputs.dim() == 3:
                embedding = outputs.mean(dim=1).cpu().numpy().tolist()[0]
            else:
                embedding = outputs.cpu().numpy().tolist()[0]
        elif hasattr(outputs, "embeddings"):
            embedding = outputs.embeddings.cpu().numpy().tolist()[0]
        else:
            embedding = (
                outputs[0].cpu().numpy().tolist()[0]
                if isinstance(outputs, tuple)
                else outputs.cpu().numpy().tolist()[0]
            )

    return embedding


def query_vision_rag(
    query: str, n_results: int = 5, show_images: bool = False
) -> List[Dict]:
    """
    Query the vision RAG database.

    Args:
        query: Natural language query (e.g., "trend day chart")
        n_results: Number of results to return
        show_images: Whether to open images in viewer

    Returns:
        List of results with metadata
    """
    import chromadb

    if not CHROMA_DB_DIR.exists():
        print("❌ Vision RAG database not found. Run setup_rag_vision.py first.")
        sys.exit(1)

    # Generate query embedding
    query_embedding = embed_query(query)

    # Search database
    client = chromadb.PersistentClient(path=str(CHROMA_DB_DIR))
    collection = client.get_collection("market_profile_vision")

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    # Format results
    output = []
    for doc, metadata, distance in zip(
        results["documents"][0], results["metadatas"][0], results["distances"][0]
    ):
        result = {
            "description": doc,
            "source": metadata.get("source_file", "Unknown"),
            "page": metadata.get("page_number", "N/A"),
            "image_path": metadata.get("image_path", ""),
            "similarity": round(1 - distance, 3),
        }
        output.append(result)

        # Optionally open image
        if show_images and result["image_path"]:
            try:
                from PIL import Image

                img = Image.open(result["image_path"])
                img.show()
            except Exception as e:
                print(f"  Could not open image: {e}")

    return output


def format_results(results: List[Dict]) -> str:
    """Format results for display."""
    lines = []

    for i, result in enumerate(results, 1):
        lines.append(f"\n{'=' * 60}")
        lines.append(f"Result {i} | Similarity: {result['similarity']:.1%}")
        lines.append(f"Source: {result['source']} | Page: {result['page']}")
        lines.append(f"Image: {result['image_path']}")
        lines.append("-" * 60)

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Query Market Profile Vision RAG")
    parser.add_argument(
        "query", type=str, help="Your visual search query (e.g., 'trend day chart')"
    )
    parser.add_argument(
        "--results", "-n", type=int, default=5, help="Number of results (default: 5)"
    )
    parser.add_argument(
        "--show", "-s", action="store_true", help="Open result images in viewer"
    )

    args = parser.parse_args()

    print(f"\n🔍 Searching for: {args.query}")
    print("=" * 60)

    results = query_vision_rag(args.query, n_results=args.results, show_images=args.show)

    print(format_results(results))
    print(f"\n{'=' * 60}")
    print(f"Found {len(results)} matching pages")

    if not args.show:
        print("\nTip: Use --show flag to open images in viewer")


if __name__ == "__main__":
    main()
