"""
Optimized Vision RAG Setup for Market Profile Documents

Optimized for:
- RTX 3060 12GB GPU
- Processes one PDF at a time to manage memory
- Uses GPU for all embeddings
- Shows clear progress

Requirements:
    pip install colpali-engine pymupdf chromadb torch pillow

No external dependencies needed (PyMuPDF handles PDF rendering)

Author: Antigravity Assistant
"""

import gc
import os
import sys
import time
from pathlib import Path
from typing import List

# Force CUDA
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TF_USE_LEGACY_KERAS"] = "1"

SCRIPT_DIR = Path(__file__).parent
RESOURCES_DIR = SCRIPT_DIR.parent / "resources"
CHROMA_DB_DIR = SCRIPT_DIR / "chroma_db_vision"
PAGE_IMAGES_DIR = SCRIPT_DIR / "page_images"

# Custom cache directory on fast SSD for faster model loading
# Model cache: uses standard HuggingFace cache dir, portable across all OSes
COLQWEN2_CACHE_DIR = Path.home() / ".cache" / "huggingface" / "colqwen2"

# Configuration for RTX 3060 12GB
DPI = 150  # Resolution for PDF rendering
BATCH_SIZE = 2  # Small batch for 12GB VRAM safety
MAX_PAGES_IN_MEMORY = 50  # Process in chunks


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
    print("System Check")
    print("=" * 60)

    print(f"Python: {sys.version.split()[0]}")
    print(f"PyTorch: {torch.__version__}")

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

    # Check colpali
    try:
        from colpali_engine.models import ColQwen2, ColQwen2Processor

        print("✓ ColQwen2 available")
    except ImportError:
        print("✗ colpali-engine not installed: pip install colpali-engine")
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


def load_colqwen2():
    """Load ColQwen2 model on GPU."""
    # Disable bitsandbytes import that fails on Windows
    import sys

    import torch

    if "bitsandbytes" in sys.modules:
        del sys.modules["bitsandbytes"]

    from colpali_engine.models import ColQwen2, ColQwen2Processor

    print("Loading ColQwen2 model...")
    print(f"  Cache directory: {COLQWEN2_CACHE_DIR}")
    print("  (First run downloads ~4GB model to SSD)")

    start = time.time()

    # Load model without quantization (Windows compatible)
    # Using cache_dir on E: drive SSD for faster loading
    model = ColQwen2.from_pretrained(
        "vidore/colqwen2-v1.0",
        torch_dtype=torch.float16,  # Use FP16 to save VRAM
        device_map="cuda:0",
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        cache_dir=str(COLQWEN2_CACHE_DIR),
    )

    processor = ColQwen2Processor.from_pretrained(
        "vidore/colqwen2-v1.0",
        trust_remote_code=True,
        cache_dir=str(COLQWEN2_CACHE_DIR),
    )

    elapsed = time.time() - start
    print(f"✓ Model loaded in {elapsed:.1f}s")

    # Check VRAM usage
    vram_used = torch.cuda.memory_allocated(0) / 1024**3
    print(f"  VRAM used: {vram_used:.1f} GB")

    return model, processor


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
    model, processor, image_paths: List[Path], batch_size: int = 2
) -> List[List[float]]:
    """Embed page images in small batches."""
    import torch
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

        # Process through model using ColQwen2's process_images method
        try:
            with torch.no_grad():
                # ColQwen2Processor uses process_images for document images
                batch_inputs = processor.process_images(images)
                batch_inputs = {k: v.to("cuda:0") for k, v in batch_inputs.items()}

                # Forward pass
                outputs = model(**batch_inputs)

                # Get embeddings - ColQwen2 may return tensor directly or structured output
                if isinstance(outputs, torch.Tensor):
                    # Direct tensor output - mean pool if multi-dimensional
                    if outputs.dim() == 3:
                        embeddings = outputs.mean(
                            dim=1
                        )  # (batch, seq, hidden) -> (batch, hidden)
                    else:
                        embeddings = outputs
                elif hasattr(outputs, "embeddings"):
                    embeddings = outputs.embeddings
                elif hasattr(outputs, "last_hidden_state"):
                    embeddings = outputs.last_hidden_state.mean(dim=1)
                else:
                    # Fallback - try to access as tensor
                    embeddings = outputs[0] if isinstance(outputs, tuple) else outputs

                embeddings = embeddings.cpu().numpy().tolist()
                all_embeddings.extend(embeddings)

        except RuntimeError as e:
            if "out of memory" in str(e):
                print(f"    ⚠ OOM at batch {i}, reducing batch size...")
                clear_gpu_memory()
                # Try one at a time
                for img in images:
                    try:
                        with torch.no_grad():
                            batch_inputs = processor.process_images([img])
                            batch_inputs = {
                                k: v.to("cuda:0") for k, v in batch_inputs.items()
                            }
                            outputs = model(**batch_inputs)
                            # Handle tensor output
                            if isinstance(outputs, torch.Tensor):
                                if outputs.dim() == 3:
                                    emb = outputs.mean(dim=1)
                                else:
                                    emb = outputs
                            elif hasattr(outputs, "embeddings"):
                                emb = outputs.embeddings
                            else:
                                emb = (
                                    outputs[0] if isinstance(outputs, tuple) else outputs
                                )
                            all_embeddings.append(emb.cpu().numpy().tolist()[0])
                    except:
                        all_embeddings.append([0.0] * 128)  # Placeholder
                        clear_gpu_memory()
            else:
                raise e

        # Clear memory after each batch
        clear_gpu_memory()

        # Progress
        done = min(i + batch_size, total)
        print(f"    Embedded {done}/{total} pages", end="\r")

    print()  # New line after progress
    return all_embeddings


def process_single_pdf(
    pdf_path: Path, model, processor, collection, output_dir: Path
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
    print(f"\n[2/2] Embedding {len(image_paths)} pages...")
    embeddings = embed_pages_batch(model, processor, image_paths, BATCH_SIZE)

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
                }
            ],
        )

    print(f"  ✓ Stored {len(embeddings)} page embeddings")

    # Clear memory before next PDF
    clear_gpu_memory()

    return len(embeddings)


def test_retrieval(model, processor, collection):
    """Test the RAG with sample queries."""
    import torch

    print("\n" + "=" * 60)
    print("Testing Vision RAG")
    print("=" * 60)

    test_queries = [
        "trend day market profile",
        "P-shape profile",
        "value area diagram",
    ]

    for query in test_queries:
        print(f"\nQuery: '{query}'")

        # Generate query embedding using process_queries
        with torch.no_grad():
            batch_inputs = processor.process_queries([query])
            batch_inputs = {k: v.to("cuda:0") for k, v in batch_inputs.items()}
            outputs = model(**batch_inputs)

            # Handle tensor output
            if isinstance(outputs, torch.Tensor):
                if outputs.dim() == 3:
                    query_embedding = outputs.mean(dim=1).cpu().numpy().tolist()[0]
                else:
                    query_embedding = outputs.cpu().numpy().tolist()[0]
            elif hasattr(outputs, "embeddings"):
                query_embedding = outputs.embeddings.cpu().numpy().tolist()[0]
            else:
                query_embedding = (
                    outputs[0].cpu().numpy().tolist()[0]
                    if isinstance(outputs, tuple)
                    else outputs.cpu().numpy().tolist()[0]
                )

        # Search
        results = collection.query(query_embeddings=[query_embedding], n_results=3)

        for i, (doc, metadata) in enumerate(
            zip(results["documents"][0], results["metadatas"][0])
        ):
            source = metadata.get("source_file", "Unknown")[:30]
            page = metadata.get("page_number", "?")
            print(f"  {i + 1}. {source} - Page {page}")


def main():
    print("=" * 60)
    print("Vision RAG Setup (Optimized for RTX 3060)")
    print("=" * 60)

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
    print("Loading ColQwen2 Model")
    print("=" * 60)
    model, processor = load_colqwen2()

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
        name="market_profile_vision", metadata={"hnsw:space": "cosine"}
    )
    print(f"  ✓ Created at: {CHROMA_DB_DIR}")

    # Process each PDF
    total_pages = 0
    for pdf_path in pdf_files:
        pages = process_single_pdf(
            pdf_path, model, processor, collection, PAGE_IMAGES_DIR
        )
        total_pages += pages

    # Test retrieval
    test_retrieval(model, processor, collection)

    # Summary
    elapsed = time.time() - start_time
    print("\n" + "=" * 60)
    print("✓ Vision RAG Setup Complete!")
    print("=" * 60)
    print(f"Total pages indexed: {total_pages}")
    print(f"Time elapsed: {elapsed / 60:.1f} minutes")
    print(f"Database: {CHROMA_DB_DIR}")
    print(f"Page images: {PAGE_IMAGES_DIR}")
    print("\nYou can now search with:")
    print('  python query_rag_vision.py "trend day chart"')


if __name__ == "__main__":
    main()
