"""
RAG Re-indexing Script for Market Profile Resources

This script handles the migration to optimized embedding models:
- Text: BAAI/bge-large-en-v1.5 (from all-MiniLM-L6-v2)
- Vision: Qwen3-VL-Embedding-2B (from ColQwen2) - downloads to E: drive SSD

What it does:
1. Backs up existing databases
2. Clears the old vector stores
3. Re-runs the indexing with the new models

Usage:
    python reindex_rag.py          # Re-index text RAG only
    python reindex_rag.py --all    # Re-index both text and vision RAG
    python reindex_rag.py --vision # Re-index vision RAG only
    python reindex_rag.py --check  # Check current database status

Author: Antigravity Assistant
"""

import argparse
import shutil
import time
from datetime import datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent
CHROMA_DB_DIR = SCRIPT_DIR / "chroma_db"
VISION_DB_DIR = SCRIPT_DIR / "chroma_db_vision"
BACKUP_DIR = SCRIPT_DIR / "backups"


def check_database_status():
    """Check and report on the current database status."""
    print("=" * 60)
    print("RAG Database Status Check")
    print("=" * 60)

    # Check text database
    if CHROMA_DB_DIR.exists():
        try:
            import chromadb

            client = chromadb.PersistentClient(path=str(CHROMA_DB_DIR))
            collection = client.get_collection("market_profile_docs")
            count = collection.count()
            print(f"\n✓ Text RAG Database: {CHROMA_DB_DIR}")
            print(f"  Chunks indexed: {count}")

            # Get sample metadata to show embedding dimension
            if count > 0:
                sample = collection.peek(1)
                print(
                    f"  Sample source: {sample['metadatas'][0].get('source_file', 'Unknown')}"
                )
        except Exception as e:
            print(f"\n⚠ Text RAG Database Error: {e}")
    else:
        print(f"\n✗ Text RAG Database not found: {CHROMA_DB_DIR}")

    # Check vision database
    if VISION_DB_DIR.exists():
        try:
            import chromadb

            client = chromadb.PersistentClient(path=str(VISION_DB_DIR))
            collection = client.get_collection("market_profile_vision")
            count = collection.count()
            print(f"\n✓ Vision RAG Database: {VISION_DB_DIR}")
            print(f"  Pages indexed: {count}")
        except Exception as e:
            print(f"\n⚠ Vision RAG Database Error: {e}")
    else:
        print(f"\n✗ Vision RAG Database not found: {VISION_DB_DIR}")

    print("\n" + "=" * 60)


def backup_database(db_path: Path, name: str) -> bool:
    """Create a backup of the database."""
    if not db_path.exists():
        return False

    BACKUP_DIR.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = BACKUP_DIR / f"{name}_{timestamp}"

    print(f"\nBacking up {name} to: {backup_path}")
    try:
        shutil.copytree(db_path, backup_path)
        print("  ✓ Backup complete")
        return True
    except Exception as e:
        print(f"  ✗ Backup failed: {e}")
        return False


def reindex_text_rag():
    """Re-index the text RAG database with the new BGE model."""
    print("\n" + "=" * 60)
    print("Re-indexing Text RAG Database")
    print("=" * 60)
    print("\nThis will:")
    print("  1. Backup existing database")
    print("  2. Delete old database")
    print("  3. Re-index with BAAI/bge-large-en-v1.5")
    print("  4. Use sentence-aware chunking")

    # Backup existing
    if CHROMA_DB_DIR.exists():
        backup_database(CHROMA_DB_DIR, "chroma_db")

    # Run the setup script
    print("\nRunning setup_rag.py...")
    print("-" * 60)

    # Import and run the main function
    from setup_rag import main as setup_main

    setup_main()

    print("\n" + "=" * 60)
    print("✓ Text RAG Re-indexing Complete!")
    print("=" * 60)


def reindex_vision_rag():
    """Re-index the vision RAG database with ColQwen2."""
    print("\n" + "=" * 60)
    print("Re-indexing Vision RAG Database (ColQwen2)")
    print("=" * 60)
    print("\nThis will:")
    print("  1. Backup existing database")
    print("  2. Delete old database and page images")
    print("  3. Re-index with ColQwen2 (proven stable)")
    print("\nNote: Qwen3-VL-Embedding requires custom wrapper - pending integration")

    # Backup existing
    if VISION_DB_DIR.exists():
        backup_database(VISION_DB_DIR, "chroma_db_vision")

    # Run the ColQwen2 setup script (working version)
    print("\nRunning setup_rag_vision.py...")
    print("-" * 60)

    # Import and run the main function
    from setup_rag_vision import main as vision_main

    vision_main()

    print("\n" + "=" * 60)
    print("✓ Vision RAG Re-indexing Complete!")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Re-index Market Profile RAG databases with optimized models"
    )
    parser.add_argument(
        "--all",
        "-a",
        action="store_true",
        help="Re-index both text and vision RAG databases",
    )
    parser.add_argument(
        "--vision", "-v", action="store_true", help="Re-index vision RAG database only"
    )
    parser.add_argument(
        "--check",
        "-c",
        action="store_true",
        help="Check database status only (no re-indexing)",
    )

    args = parser.parse_args()

    if args.check:
        check_database_status()
        return

    start_time = time.time()

    print("=" * 60)
    print("Market Profile RAG Re-indexing Tool")
    print("=" * 60)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    if args.vision:
        # Vision only
        reindex_vision_rag()
    elif args.all:
        # Both databases
        reindex_text_rag()
        reindex_vision_rag()
    else:
        # Default: text only
        reindex_text_rag()

    elapsed = time.time() - start_time
    print("\n" + "=" * 60)
    print(f"Total time: {elapsed / 60:.1f} minutes")
    print("=" * 60)


if __name__ == "__main__":
    main()
