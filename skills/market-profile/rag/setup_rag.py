"""
RAG Setup Script for Market Profile Resources (Optimized)

This script indexes PDF documents into a ChromaDB vector database for
semantic search during Market Profile analysis.

Uses BAAI/bge-large-en-v1.5 for maximum retrieval accuracy with
sentence-aware chunking for better semantic coherence.

Usage:
    python setup_rag.py

Requirements:
    pip install chromadb sentence-transformers pypdf nltk

Author: Antigravity Assistant
"""

import os
import sys
from pathlib import Path

# BGE model configuration
BGE_MODEL_NAME = "BAAI/bge-large-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# Set environment variable to use tf-keras before any imports
os.environ["TF_USE_LEGACY_KERAS"] = "1"

SCRIPT_DIR = Path(__file__).parent
RESOURCES_DIR = SCRIPT_DIR.parent / "resources"
CHROMA_DB_DIR = SCRIPT_DIR / "chroma_db"


def check_dependencies():
    """Check if required packages are installed."""
    missing = []

    try:
        import chromadb

        print("✓ chromadb")
    except ImportError:
        missing.append("chromadb")

    try:
        import pypdf

        print("✓ pypdf")
    except ImportError:
        missing.append("pypdf")

    try:
        from sentence_transformers import SentenceTransformer

        print("✓ sentence-transformers")
    except ImportError as e:
        print(f"  Error importing sentence-transformers: {e}")
        missing.append("sentence-transformers")

    if missing:
        print("\nMissing required packages. Install them with:")
        print(f"  pip install {' '.join(missing)}")
        sys.exit(1)

    print("✓ All dependencies installed\n")


def load_pdfs(resources_dir: Path) -> list:
    """Load all PDF files from the resources directory using pypdf directly."""
    from pypdf import PdfReader

    all_documents = []
    pdf_files = list(resources_dir.glob("*.pdf"))

    print(f"Found {len(pdf_files)} PDF files:")
    for pdf_path in pdf_files:
        print(f"  - {pdf_path.name} ({pdf_path.stat().st_size / 1024 / 1024:.1f} MB)")

    for pdf_path in pdf_files:
        print(f"\nLoading: {pdf_path.name}...")
        try:
            reader = PdfReader(str(pdf_path))

            for page_num, page in enumerate(reader.pages):
                text = page.extract_text()
                if text and text.strip():
                    all_documents.append(
                        {
                            "content": text,
                            "metadata": {
                                "source": str(pdf_path),
                                "source_file": pdf_path.name,
                                "source_type": "pdf",
                                "page": page_num + 1,
                            },
                        }
                    )

            print(f"  ✓ Loaded {len(reader.pages)} pages")
        except Exception as e:
            print(f"  ✗ Error loading {pdf_path.name}: {e}")

    return all_documents


def load_markdown_files(resources_dir: Path) -> list:
    """Load all markdown files from the resources directory."""
    all_documents = []
    md_files = list(resources_dir.glob("*.md"))

    print(f"\nFound {len(md_files)} Markdown files:")
    for md_path in md_files:
        print(f"  - {md_path.name}")

    for md_path in md_files:
        try:
            with open(md_path, "r", encoding="utf-8") as f:
                content = f.read()

            all_documents.append(
                {
                    "content": content,
                    "metadata": {
                        "source": str(md_path),
                        "source_file": md_path.name,
                        "source_type": "markdown",
                        "page": 1,
                    },
                }
            )
            print(f"  ✓ Loaded {md_path.name}")
        except Exception as e:
            print(f"  ✗ Error loading {md_path.name}: {e}")

    return all_documents


def ensure_nltk_data():
    """Ensure NLTK punkt tokenizer is available."""
    import nltk

    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        print("Downloading NLTK punkt tokenizer...")
        nltk.download("punkt_tab", quiet=True)


def chunk_documents(
    documents: list, chunk_size: int = 1500, chunk_overlap: int = 300
) -> list:
    """
    Sentence-aware chunking for better semantic coherence.

    Uses NLTK sentence tokenization to ensure chunks don't split
    mid-sentence, improving retrieval quality significantly.

    Args:
        documents: List of document dicts with 'content' and 'metadata'
        chunk_size: Target chunk size in characters (default: 1500)
        chunk_overlap: Overlap size in characters (default: 300)

    Returns:
        List of chunk dicts with 'content' and 'metadata'
    """
    from nltk.tokenize import sent_tokenize

    ensure_nltk_data()
    chunks = []

    for doc in documents:
        text = doc["content"]
        metadata = doc["metadata"]

        # Skip empty documents
        if not text or not text.strip():
            continue

        # Tokenize into sentences
        try:
            sentences = sent_tokenize(text)
        except Exception:
            # Fallback to simple splitting if sentence tokenization fails
            sentences = [s.strip() + "." for s in text.split(".") if s.strip()]

        if not sentences:
            continue

        current_chunk = []
        current_length = 0

        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            sentence_length = len(sentence)

            # If adding this sentence exceeds chunk size and we have content
            if current_length + sentence_length > chunk_size and current_chunk:
                # Save current chunk
                chunk_text = " ".join(current_chunk)
                if chunk_text.strip():
                    chunks.append(
                        {"content": chunk_text.strip(), "metadata": metadata.copy()}
                    )

                # Calculate overlap: keep sentences from end until we reach overlap size
                overlap_length = 0
                overlap_sentences = []
                for s in reversed(current_chunk):
                    if overlap_length + len(s) <= chunk_overlap:
                        overlap_sentences.insert(0, s)
                        overlap_length += len(s) + 1  # +1 for space
                    else:
                        break

                current_chunk = overlap_sentences
                current_length = sum(len(s) + 1 for s in current_chunk)

            current_chunk.append(sentence)
            current_length += sentence_length + 1  # +1 for space between sentences

        # Don't forget the last chunk
        if current_chunk:
            chunk_text = " ".join(current_chunk)
            if chunk_text.strip():
                chunks.append(
                    {"content": chunk_text.strip(), "metadata": metadata.copy()}
                )

    print(
        f"\n✓ Split into {len(chunks)} chunks (sentence-aware, target_size={chunk_size}, overlap={chunk_overlap})"
    )
    return chunks


def create_collection(db_path: Path):
    """Initialize ChromaDB and create the collection."""
    import shutil

    import chromadb

    if db_path.exists():
        shutil.rmtree(db_path)
        print("  (Removed existing database)")

    client = chromadb.PersistentClient(path=str(db_path))
    collection = client.create_collection(
        name="market_profile_docs", metadata={"hnsw:space": "cosine"}
    )
    return collection


def process_and_store_pdf(pdf_path: Path, collection, model):
    """Process a single PDF using pypdf and store chunks page-by-page to minimize RAM."""
    import gc
    import uuid

    import torch
    from pypdf import PdfReader

    print(f"\nProcessing: {pdf_path.name}...")
    try:
        reader = PdfReader(str(pdf_path))
        num_pages = len(reader.pages)

        for page_num in range(num_pages):
            try:
                # Access page by index to avoid keeping references
                page = reader.pages[page_num]
                text = page.extract_text()

                # Release page object immediately
                del page

                if not text or not text.strip():
                    continue

                # Process this single page
                page_doc = {
                    "content": text,
                    "metadata": {
                        "source_file": pdf_path.name,
                        "page": page_num + 1,
                        "source_type": "pdf",
                    },
                }

                # Chunk only this page
                chunks = chunk_documents([page_doc])
                del page_doc

                if not chunks:
                    continue

                # Embed and add ONLY these chunks immediately
                texts = [chunk["content"] for chunk in chunks]
                metadatas = [chunk["metadata"] for chunk in chunks]
                ids = [str(uuid.uuid4()) for _ in range(len(chunks))]

                # Embed with no_grad to save memory
                with torch.no_grad():
                    embeddings = model.encode(
                        texts, show_progress_bar=False, convert_to_numpy=True
                    ).tolist()

                # Add to Chroma
                collection.add(
                    embeddings=embeddings, documents=texts, metadatas=metadatas, ids=ids
                )

                # Explicit cleanup
                del texts, metadatas, ids, embeddings, chunks, text

            except Exception as e:
                print(f"  ⚠ Error on page {page_num + 1}: {e}")

            # Aggressive GC every 10 pages
            if (page_num + 1) % 10 == 0:
                gc.collect()
                print(f"  Processed {page_num + 1}/{num_pages} pages...", end="\r")

        del reader
        gc.collect()

        print(f"  ✓ Finished {pdf_path.name} ({num_pages} pages)")

    except Exception as e:
        print(f"  ✗ Error opening PDF: {e}")
        import traceback

        traceback.print_exc()


def store_chunks(chunks: list, collection, model):
    """Legacy function - unused but kept for compatibility if needed."""
    pass


def test_retrieval(db_path: Path):
    """Test the RAG system with a sample query using BGE model."""
    import chromadb
    import torch
    from sentence_transformers import SentenceTransformer

    print("\n" + "=" * 60)
    print("Testing RAG Retrieval (BGE-Large)")
    print("=" * 60)

    # Load model and database
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(BGE_MODEL_NAME, device=device)
    client = chromadb.PersistentClient(path=str(db_path))
    collection = client.get_collection("market_profile_docs")

    # Test queries
    test_queries = [
        "What is a trend day?",
        "How do I identify other timeframe traders?",
        "What is the Initial Balance?",
    ]

    for query in test_queries:
        print(f"\nQuery: {query}")
        print("-" * 40)

        # Generate query embedding with BGE instruction prefix
        query_with_prefix = BGE_QUERY_PREFIX + query
        query_embedding = model.encode([query_with_prefix]).tolist()

        # Search
        results = collection.query(query_embeddings=query_embedding, n_results=2)

        for i, (doc, metadata, distance) in enumerate(
            zip(results["documents"][0], results["metadatas"][0], results["distances"][0])
        ):
            source = metadata.get("source_file", "Unknown")
            page = metadata.get("page", "N/A")
            similarity = 1 - distance
            print(
                f"\nResult {i + 1} (from {source}, page {page}) - Similarity: {similarity:.1%}"
            )
            print(f"  {doc[:200]}...")


def main():
    print("=" * 60)
    print("Market Profile RAG Setup (Optimized - BGE-Large)")
    print("=" * 60)
    print(f"Using model: {BGE_MODEL_NAME}")
    print("Chunking: Sentence-aware with 1500 char chunks, 300 overlap")

    check_dependencies()

    if not RESOURCES_DIR.exists():
        print(f"ERROR: Resources directory not found: {RESOURCES_DIR}")
        sys.exit(1)

    # Ensure NLTK data is available
    ensure_nltk_data()

    # Initialize model
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nInitializing embedding model on {device.upper()}...")
    print(f"  Model: {BGE_MODEL_NAME}")

    # Load BGE-Large model on GPU for maximum accuracy
    model = SentenceTransformer(BGE_MODEL_NAME, device=device)

    # Show VRAM usage
    if device == "cuda":
        vram_used = torch.cuda.memory_allocated(0) / 1024**3
        print(f"  VRAM used: {vram_used:.2f} GB")

    # Initialize DB
    collection = create_collection(CHROMA_DB_DIR)

    # Process PDFs
    pdf_files = list(RESOURCES_DIR.glob("*.pdf"))
    for pdf_path in pdf_files:
        process_and_store_pdf(pdf_path, collection, model)

    # Process Markdown files
    md_files = list(RESOURCES_DIR.glob("*.md"))
    for md_path in md_files:
        print(f"\nProcessing: {md_path.name}...")
        try:
            import uuid

            with open(md_path, "r", encoding="utf-8") as f:
                content = f.read()
            doc = {
                "content": content,
                "metadata": {
                    "source_file": md_path.name,
                    "page": 1,
                    "source_type": "markdown",
                },
            }
            chunks = chunk_documents([doc])

            if chunks:
                # Embed chunks
                texts = [chunk["content"] for chunk in chunks]
                metadatas = [chunk["metadata"] for chunk in chunks]
                ids = [str(uuid.uuid4()) for _ in range(len(chunks))]

                with torch.no_grad():
                    embeddings = model.encode(
                        texts, show_progress_bar=False, convert_to_numpy=True
                    ).tolist()

                # Add to collection
                collection.add(
                    embeddings=embeddings, documents=texts, metadatas=metadatas, ids=ids
                )

            print(f"  ✓ Finished {md_path.name} ({len(chunks)} chunks)")
        except Exception as e:
            print(f"  ✗ Error: {e}")

    # Test retrieval
    test_retrieval(CHROMA_DB_DIR)

    print("\n" + "=" * 60)
    print("✓ RAG Setup Complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
