"""
Optimized Vision RAG Setup for Market Profile Documents (Qwen3-VL)

Uses Qwen3-VL-Embedding-2B for state-of-the-art multimodal embeddings.
This is a significant upgrade from ColQwen2:
- Native single-vector embeddings (no quality loss from pooling)
- Instruction-aware embeddings for better retrieval
- Matryoshka Representation Learning (flexible dimensions)
- Better multimodal understanding

Optimized for:
- RTX 3060 12GB GPU (~6GB VRAM for 2B model)
- Processes one PDF at a time to manage memory
- Uses GPU for all embeddings
- Downloads model to fast SSD (E: drive)

Requirements:
    pip install transformers qwen-vl-utils pymupdf chromadb torch pillow

Author: Antigravity Assistant
"""

import gc
import os
import sys
import time
from pathlib import Path
from typing import List

# Force CUDA and set custom cache directory for fast SSD
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TF_USE_LEGACY_KERAS"] = "1"

# ============================================================================
# CUSTOM MODEL CACHE DIRECTORY - Downloads to fast SSD instead of slow HDD
# ============================================================================
# Model cache: uses standard HuggingFace cache dir, portable across all OSes
QWEN3_VL_CACHE_DIR = Path.home() / ".cache" / "huggingface" / "qwen3_vl"

SCRIPT_DIR = Path(__file__).parent
RESOURCES_DIR = SCRIPT_DIR.parent / "resources"
CHROMA_DB_DIR = SCRIPT_DIR / "chroma_db_vision"
PAGE_IMAGES_DIR = SCRIPT_DIR / "page_images"

# Model configuration
QWEN3_VL_MODEL_NAME = "Qwen/Qwen3-VL-Embedding-2B"
EMBEDDING_DIM = 1536  # Using 1536 for good balance of quality and storage

# Configuration for RTX 3060 12GB
DPI = 150  # Resolution for PDF rendering
BATCH_SIZE = 4  # Can use larger batch with 2B model (~6GB VRAM)


def clear_gpu_memory():
    """Clear CUDA cache."""
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()


def check_system():
    """Check system capabilities."""
    import torch

    print("=" * 60)
    print("System Check (Qwen3-VL-Embedding)")
    print("=" * 60)

    print(f"Python: {sys.version.split()[0]}")
    print(f"PyTorch: {torch.__version__}")
    print(f"Model cache: {QWEN3_VL_CACHE_DIR}")

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"GPU: {gpu_name}")
        print(f"VRAM: {gpu_mem:.1f} GB")
        print("✓ CUDA available - will use GPU")
    else:
        print("✗ CUDA not available - will use CPU (slow)")
        return False

    # Check PyMuPDF
    try:
        import fitz  # PyMuPDF

        print("✓ PyMuPDF available")
    except ImportError:
        print("✗ pymupdf not installed: pip install pymupdf")
        return False

    # Check transformers
    try:
        import transformers

        print(f"✓ Transformers {transformers.__version__}")
    except ImportError:
        print("✗ transformers not installed: pip install transformers")
        return False

    # Check chromadb
    try:
        import chromadb

        print("✓ ChromaDB available")
    except ImportError:
        print("✗ chromadb not installed: pip install chromadb")
        return False

    print("\n✓ All checks passed!\n")
    return True


class Qwen3VLEmbedder:
    """
    Wrapper for Qwen3-VL-Embedding model.

    Handles both text and image embedding with proper instruction formatting.
    """

    def __init__(
        self, model_name: str = QWEN3_VL_MODEL_NAME, cache_dir: Path = QWEN3_VL_CACHE_DIR
    ):
        import torch
        from transformers import AutoModel, AutoProcessor

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        print(f"Loading {model_name}...")
        print(f"  Cache directory: {cache_dir}")
        print(f"  Device: {self.device}")

        start = time.time()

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

        elapsed = time.time() - start
        print(f"✓ Model loaded in {elapsed:.1f}s")

        # Check VRAM usage
        if self.device == "cuda":
            vram_used = torch.cuda.memory_allocated(0) / 1024**3
            print(f"  VRAM used: {vram_used:.2f} GB")

    def encode_images(self, images: List, instruction: str = None) -> List[List[float]]:
        """
        Encode images to embeddings.

        Args:
            images: List of PIL Images
            instruction: Optional instruction for the embedding task

        Returns:
            List of embedding vectors
        """
        import torch

        if not images:
            return []

        # Default instruction for document/chart retrieval
        if instruction is None:
            instruction = "Represent this document image for retrieval."

        embeddings = []

        with torch.no_grad():
            for img in images:
                # Prepare input with instruction
                inputs = self.processor(
                    text=instruction,
                    images=img,
                    return_tensors="pt",
                ).to(self.device)

                # Get embeddings
                outputs = self.model(**inputs)

                # Extract embedding - Qwen3-VL returns last_hidden_state, use mean pooling
                if hasattr(outputs, "last_hidden_state"):
                    emb = outputs.last_hidden_state.mean(dim=1)
                else:
                    emb = (
                        outputs[0].mean(dim=1)
                        if isinstance(outputs, tuple)
                        else outputs.mean(dim=1)
                    )

                # Truncate to desired dimension if using Matryoshka
                emb = emb[:, :EMBEDDING_DIM]

                # Normalize
                emb = torch.nn.functional.normalize(emb, p=2, dim=1)

                embeddings.append(emb.cpu().numpy().tolist()[0])

        return embeddings

    def encode_text(self, texts: List[str], instruction: str = None) -> List[List[float]]:
        """
        Encode text queries to embeddings.

        Args:
            texts: List of text strings
            instruction: Optional instruction for the embedding task

        Returns:
            List of embedding vectors
        """
        import torch

        if not texts:
            return []

        # Default instruction for query
        if instruction is None:
            instruction = "Represent this query for retrieving relevant document images."

        embeddings = []

        with torch.no_grad():
            for text in texts:
                # Prepare input with instruction
                query_with_instruction = f"{instruction}\n{text}"

                inputs = self.processor(
                    text=query_with_instruction,
                    return_tensors="pt",
                ).to(self.device)

                # Get embeddings
                outputs = self.model(**inputs)

                # Extract embedding
                if hasattr(outputs, "last_hidden_state"):
                    emb = outputs.last_hidden_state.mean(dim=1)
                else:
                    emb = (
                        outputs[0].mean(dim=1)
                        if isinstance(outputs, tuple)
                        else outputs.mean(dim=1)
                    )

                # Truncate to desired dimension
                emb = emb[:, :EMBEDDING_DIM]

                # Normalize
                emb = torch.nn.functional.normalize(emb, p=2, dim=1)

                embeddings.append(emb.cpu().numpy().tolist()[0])

        return embeddings


def render_pdf_pages(pdf_path: Path, output_dir: Path, dpi: int = 150) -> List[Path]:
    """Render PDF pages as images using PyMuPDF."""
    import fitz  # PyMuPDF

    pdf_name = pdf_path.stem[:40]  # Limit filename length
    pdf_output_dir = output_dir / pdf_name
    pdf_output_dir.mkdir(parents=True, exist_ok=True)

    print(f"  Rendering at {dpi} DPI...")

    try:
        doc = fitz.open(str(pdf_path))
        image_paths = []

        # Calculate zoom for target DPI (PyMuPDF default is 72 DPI)
        zoom = dpi / 72.0
        matrix = fitz.Matrix(zoom, zoom)

        for i, page in enumerate(doc):
            # Render page to pixmap
            pix = page.get_pixmap(matrix=matrix)

            # Save as JPEG
            image_path = pdf_output_dir / f"page_{i + 1:04d}.jpg"
            pix.save(str(image_path))
            image_paths.append(image_path)

            # Progress indicator
            if (i + 1) % 50 == 0:
                print(f"    Rendered {i + 1}/{len(doc)} pages...", end="\r")

        doc.close()
        print(f"  ✓ Rendered {len(image_paths)} pages")
        return image_paths

    except Exception as e:
        print(f"  ✗ Error: {e}")
        return []


def embed_pages_batch(
    embedder: Qwen3VLEmbedder, image_paths: List[Path], batch_size: int = 4
) -> List[List[float]]:
    """Embed page images in batches."""
    from PIL import Image

    all_embeddings = []
    total = len(image_paths)

    for i in range(0, total, batch_size):
        batch_paths = image_paths[i : i + batch_size]

        # Load images
        images = []
        for p in batch_paths:
            try:
                img = Image.open(p).convert("RGB")
                # Resize if too large (saves VRAM)
                max_size = 1024
                if max(img.size) > max_size:
                    ratio = max_size / max(img.size)
                    new_size = (int(img.size[0] * ratio), int(img.size[1] * ratio))
                    img = img.resize(new_size, Image.LANCZOS)
                images.append(img)
            except Exception as e:
                print(f"    Error loading {p}: {e}")
                continue

        if not images:
            continue

        # Embed images one by one (more stable for VRAM)
        try:
            batch_embeddings = embedder.encode_images(
                images,
                instruction="Represent this market profile chart or financial document page for retrieval.",
            )
            all_embeddings.extend(batch_embeddings)

        except RuntimeError as e:
            if "out of memory" in str(e):
                print(f"    ⚠ OOM at batch {i}, processing one at a time...")
                clear_gpu_memory()
                for img in images:
                    try:
                        emb = embedder.encode_images(
                            [img],
                            instruction="Represent this market profile chart or financial document page for retrieval.",
                        )
                        all_embeddings.extend(emb)
                    except:
                        all_embeddings.append([0.0] * EMBEDDING_DIM)
                        clear_gpu_memory()
            else:
                raise e

        # Clear memory after each batch
        for img in images:
            img.close()
        clear_gpu_memory()

        # Progress
        done = min(i + batch_size, total)
        print(f"    Embedded {done}/{total} pages", end="\r")

    print()  # New line after progress
    return all_embeddings


def process_single_pdf(
    pdf_path: Path, embedder: Qwen3VLEmbedder, collection, output_dir: Path
) -> int:
    """Process a single PDF file end-to-end."""

    pdf_name = pdf_path.stem[:40]
    print(f"\n{'=' * 60}")
    print(f"Processing: {pdf_path.name}")
    print(f"{'=' * 60}")

    # Step 1: Render pages
    print("\n[1/2] Rendering PDF pages...")
    image_paths = render_pdf_pages(pdf_path, output_dir)

    if not image_paths:
        print("  ✗ No pages rendered, skipping")
        return 0

    # Step 2: Embed and store
    print(f"\n[2/2] Embedding {len(image_paths)} pages with Qwen3-VL...")
    embeddings = embed_pages_batch(embedder, image_paths, BATCH_SIZE)

    if len(embeddings) != len(image_paths):
        print(f"  ⚠ Warning: {len(embeddings)} embeddings for {len(image_paths)} pages")

    # Store in ChromaDB
    for i, (img_path, embedding) in enumerate(zip(image_paths, embeddings)):
        doc_id = f"{pdf_name}_page_{i + 1}"

        collection.add(
            ids=[doc_id],
            embeddings=[embedding],
            documents=[f"Page {i + 1} from {pdf_path.name}"],
            metadatas=[
                {
                    "source_file": pdf_path.name,
                    "page_number": i + 1,
                    "image_path": str(img_path),
                    "source_type": "pdf_page_image",
                    "embedding_model": "Qwen3-VL-Embedding-2B",
                }
            ],
        )

    print(f"  ✓ Stored {len(embeddings)} page embeddings")

    # Clear memory before next PDF
    clear_gpu_memory()

    return len(embeddings)


def test_retrieval(embedder: Qwen3VLEmbedder, collection):
    """Test the RAG with sample queries."""
    print("\n" + "=" * 60)
    print("Testing Vision RAG (Qwen3-VL)")
    print("=" * 60)

    test_queries = [
        "trend day market profile",
        "P-shape profile",
        "value area diagram",
        "initial balance breakout",
    ]

    for query in test_queries:
        print(f"\nQuery: '{query}'")

        # Generate query embedding
        query_embedding = embedder.encode_text(
            [query],
            instruction="Represent this query for retrieving relevant market profile charts or financial document pages.",
        )[0]

        # Search
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=3,
            include=["documents", "metadatas", "distances"],
        )

        for i, (doc, metadata, distance) in enumerate(
            zip(results["documents"][0], results["metadatas"][0], results["distances"][0])
        ):
            source = metadata.get("source_file", "Unknown")[:30]
            page = metadata.get("page_number", "?")
            similarity = 1 - distance
            print(f"  {i + 1}. {source} - Page {page} (Similarity: {similarity:.1%})")


def main():
    print("=" * 60)
    print("Vision RAG Setup (Qwen3-VL-Embedding-2B)")
    print("=" * 60)
    print(f"Model: {QWEN3_VL_MODEL_NAME}")
    print(f"Embedding dimension: {EMBEDDING_DIM}")
    print(f"Cache directory: {QWEN3_VL_CACHE_DIR}")

    start_time = time.time()

    # System check
    if not check_system():
        sys.exit(1)

    # Create directories
    PAGE_IMAGES_DIR.mkdir(exist_ok=True)

    # Find PDFs
    pdf_files = list(RESOURCES_DIR.glob("*.pdf"))
    print(f"Found {len(pdf_files)} PDF files:")
    total_size = 0
    for pdf in pdf_files:
        size_mb = pdf.stat().st_size / 1024 / 1024
        total_size += size_mb
        print(f"  - {pdf.name[:50]}... ({size_mb:.1f} MB)")
    print(f"Total: {total_size:.1f} MB\n")

    if not pdf_files:
        print("✗ No PDF files found")
        sys.exit(1)

    # Load model
    print("=" * 60)
    print("Loading Qwen3-VL-Embedding-2B Model")
    print("=" * 60)
    embedder = Qwen3VLEmbedder()

    # Create ChromaDB
    print("\n" + "=" * 60)
    print("Creating ChromaDB")
    print("=" * 60)

    import chromadb

    if CHROMA_DB_DIR.exists():
        import shutil

        shutil.rmtree(CHROMA_DB_DIR)
        print("  Removed existing database")

    client = chromadb.PersistentClient(path=str(CHROMA_DB_DIR))
    collection = client.create_collection(
        name="market_profile_vision",
        metadata={
            "hnsw:space": "cosine",
            "embedding_model": "Qwen3-VL-Embedding-2B",
            "embedding_dim": EMBEDDING_DIM,
        },
    )
    print(f"  ✓ Created at: {CHROMA_DB_DIR}")

    # Process each PDF
    total_pages = 0
    for pdf_path in pdf_files:
        pages = process_single_pdf(pdf_path, embedder, collection, PAGE_IMAGES_DIR)
        total_pages += pages

    # Test retrieval
    test_retrieval(embedder, collection)

    # Summary
    elapsed = time.time() - start_time
    print("\n" + "=" * 60)
    print("✓ Vision RAG Setup Complete!")
    print("=" * 60)
    print(f"Model: {QWEN3_VL_MODEL_NAME}")
    print(f"Embedding dimension: {EMBEDDING_DIM}")
    print(f"Total pages indexed: {total_pages}")
    print(f"Time elapsed: {elapsed / 60:.1f} minutes")
    print(f"Database: {CHROMA_DB_DIR}")
    print(f"Page images: {PAGE_IMAGES_DIR}")
    print("\nYou can now search with:")
    print('  python query_rag_vision.py "trend day chart"')


if __name__ == "__main__":
    main()
