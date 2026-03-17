"""
Vision RAG Query Script for Market Profile Documents (Qwen3-VL)

Query your Market Profile documents using Qwen3-VL-Embedding-2B.
Can find specific charts, diagrams, and profile shapes.

Usage:
    python query_rag_vision_qwen3.py "trend day chart"
    python query_rag_vision_qwen3.py "P-shape profile example" --results 5

Author: Antigravity Assistant
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List

SCRIPT_DIR = Path(__file__).parent
CHROMA_DB_DIR = SCRIPT_DIR / "chroma_db_vision"
PAGE_IMAGES_DIR = SCRIPT_DIR / "page_images"

# Model configuration - must match setup_rag_vision_qwen3.py
QWEN3_VL_MODEL_NAME = "Qwen/Qwen3-VL-Embedding-2B"
# Model cache: uses standard HuggingFace cache dir, portable across all OSes
QWEN3_VL_CACHE_DIR = Path.home() / ".cache" / "huggingface" / "qwen3_vl"
EMBEDDING_DIM = 1536

# Cache for model
_embedder = None


class Qwen3VLEmbedder:
    """
    Wrapper for Qwen3-VL-Embedding model (query-only version).
    """

    def __init__(
        self, model_name: str = QWEN3_VL_MODEL_NAME, cache_dir: Path = QWEN3_VL_CACHE_DIR
    ):
        import torch
        from transformers import AutoModel, AutoProcessor

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        print(f"Loading {model_name} on {self.device.upper()}...")

        # Load model with FP16 for VRAM efficiency
        self.model = AutoModel.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map=self.device,
            trust_remote_code=True,
            cache_dir=str(cache_dir),
        )

        self.processor = AutoProcessor.from_pretrained(
            model_name,
            trust_remote_code=True,
            cache_dir=str(cache_dir),
        )

        self.model.eval()
        print("✓ Model loaded")

    def encode_text(self, texts: List[str], instruction: str = None) -> List[List[float]]:
        """Encode text queries to embeddings."""
        import torch

        if not texts:
            return []

        if instruction is None:
            instruction = "Represent this query for retrieving relevant market profile charts or financial document pages."

        embeddings = []

        with torch.no_grad():
            for text in texts:
                query_with_instruction = f"{instruction}\n{text}"

                inputs = self.processor(
                    text=query_with_instruction,
                    return_tensors="pt",
                ).to(self.device)

                outputs = self.model(**inputs)

                if hasattr(outputs, "last_hidden_state"):
                    emb = outputs.last_hidden_state.mean(dim=1)
                else:
                    emb = (
                        outputs[0].mean(dim=1)
                        if isinstance(outputs, tuple)
                        else outputs.mean(dim=1)
                    )

                # Truncate to match indexed dimension
                emb = emb[:, :EMBEDDING_DIM]

                # Normalize
                emb = torch.nn.functional.normalize(emb, p=2, dim=1)

                embeddings.append(emb.cpu().numpy().tolist()[0])

        return embeddings


def get_embedder():
    """Lazy load the Qwen3-VL embedder."""
    global _embedder
    if _embedder is None:
        _embedder = Qwen3VLEmbedder()
    return _embedder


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
        print("❌ Vision RAG database not found. Run setup_rag_vision_qwen3.py first.")
        sys.exit(1)

    # Get embedder and generate query embedding
    embedder = get_embedder()
    query_embedding = embedder.encode_text([query])[0]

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
    parser = argparse.ArgumentParser(
        description="Query Market Profile Vision RAG (Qwen3-VL)"
    )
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
    print("📚 Model: Qwen3-VL-Embedding-2B")
    print("=" * 60)

    results = query_vision_rag(args.query, n_results=args.results, show_images=args.show)

    print(format_results(results))
    print(f"\n{'=' * 60}")
    print(f"Found {len(results)} matching pages")

    if not args.show:
        print("\nTip: Use --show flag to open images in viewer")


if __name__ == "__main__":
    main()
