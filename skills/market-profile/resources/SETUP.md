# 📚 Resources Folder — Setup Guide

This folder is intentionally **empty** in the repository. You need to populate it with your own PDF books before you can build the RAG knowledge base.

---

## What To Put Here

Place your Market Profile PDF books in **this folder** (`skills/market-profile/resources/`).

### Recommended Books

| Book | Author | Why It's Useful |
|------|--------|----------------|
| *Mind Over Markets* | James Dalton | The definitive AMT reference — day types, OTF activity, value area theory |
| *CME Group Market Profile Handbook* | CME Group | Official Market Profile methodology (freely available from CME) |
| Any other trading/Market Profile books you own | — | The RAG supports any PDF |

> **Where to get the CME Handbook:** Search "CME Group Market Profile Handbook PDF" — it is freely distributed by CME Group on their website.

---

## Optional: Add Custom Markdown Notes

You can also place `.md` (Markdown) files here with your own trading notes, strategies, or observations. These will be indexed by the **Text RAG** (not Vision RAG).

Example files you might create:
- `my_nifty_observations.md` — Personal Nifty-specific patterns you've noticed
- `my_trade_setups.md` — Custom setups you've developed
- `session_notes.md` — Daily analysis notes

---

## After Adding Files

### Build Both Text + Vision Databases (Recommended)

```bash
# Takes ~15–20 minutes for a full PDF library
python skills/market-profile/rag/reindex_rag.py --all
```

### Build Text Database Only (Faster)

```bash
# Takes ~2 minutes, no GPU required
python skills/market-profile/rag/setup_rag.py
```

### Build Vision Database Only

```bash
# Requires ~4GB VRAM (GPU)
python skills/market-profile/rag/setup_rag_vision.py
```

---

## Reindex After Adding New Books

Every time you add a new PDF, run:

```bash
python skills/market-profile/rag/reindex_rag.py --all
```

Every time you add/edit a markdown file only:

```bash
python skills/market-profile/rag/reindex_rag.py
```

Check current indexing status:

```bash
python skills/market-profile/rag/reindex_rag.py --check
```

---

## What Gets Created (Auto-Generated, Not in Repo)

After running the setup scripts, the following folders are created **locally** (they are excluded from the repo via `.gitignore`):

| Folder | Size | Contents |
|--------|------|----------|
| `rag/chroma_db/` | ~500MB–2GB | Text embeddings database |
| `rag/chroma_db_vision/` | ~2–5GB | Vision embeddings database |
| `rag/page_images/` | ~500MB–1GB | PDF pages rendered as images |
| `rag/backups/` | Varies | Automatic backups before re-indexing |

These are machine-generated and must be built locally by each user from their own PDF copies.
