# 📊 Market Profile Analyzer — Nifty

> High-precision Market Profile and TPO analysis for Nifty using **Auction Market Theory (AMT)** principles, enhanced by a **RAG knowledge base** built from James Dalton's *Mind Over Markets* and the CME Market Profile Handbook.

## 🎬 Watch the Full Walkthrough

[![Watch on YouTube](https://img.youtube.com/vi/we2hbQDu0Rk/maxresdefault.jpg)](https://www.youtube.com/watch?v=we2hbQDu0Rk)

> 👆 Click the thumbnail to watch the complete setup and usage tutorial on YouTube.

---

## 🧠 What This Does

Combines live/EOD market data with an AI-powered knowledge base for expert-level Market Profile analysis:

- 🟢 **Live Session** — Developing TPO profile during market hours (09:15–15:30 IST)
- 🔴 **End-of-Day** — Complete session data + visual TPO chart after market close
- 🧠 **RAG Knowledge Base** — Instant retrieval from Market Profile books (text + vision)

---

## 📁 Repo Structure

```
market-profile-analyzer/
├── fetch_live_today.py              # Live developing TPO profile (during market hours)
├── tpo_mp_eod_v2.py                 # End-of-day complete profile + chart
├── tpo_helper_v2.py                 # Core TPO calculation engine
├── tpo_helper_intra.py              # Intraday TPO helpers
├── tpo_helper_simple.py             # Simplified helpers
├── tpo_helper2.py                   # Additional helper utilities
├── requirements.txt                 # Python dependencies
├── .gitignore                       # Files excluded from repo
└── skills/market-profile/
    ├── SKILL.md                     # AI agent instructions
    ├── resources/
    │   └── SETUP.md                 # ← How to add YOUR books here
    └── rag/
        ├── query_unified.py         # Hybrid text + vision search
        ├── query_rag.py             # Text-only RAG search
        ├── query_rag_vision.py      # Vision RAG search (ColQwen2)
        ├── query_rag_vision_qwen3.py# Vision RAG (Qwen3 variant)
        ├── reindex_rag.py           # Re-index after adding documents
        ├── setup_rag.py             # First-time text RAG setup
        ├── setup_rag_vision.py      # First-time vision RAG setup
        ├── setup_rag_vision_qwen3.py# Vision RAG setup (Qwen3)
        └── rag_interface.py         # Unified RAG interface
```

> **Note:** The `resources/` folder contains NO PDFs — they are copyrighted. See [`resources/SETUP.md`](skills/market-profile/resources/SETUP.md) for instructions on adding your own books.
> The ChromaDB databases (`rag/chroma_db/`, `rag/chroma_db_vision/`) are NOT included — they are built locally from your own PDFs.

---

## 🚀 First-Time Setup

### 1. Clone the Repository

```bash
git clone https://github.com/beinghorizontal/market_profile_github_repo.git
cd market_profile_github_repo
```

### 2. Create & Activate Conda Environment

```bash
conda create -n market-profile python=3.11
conda activate market-profile
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Add Your PDF Books

Place your Market Profile books as PDFs in:
```
skills/market-profile/resources/
```

You will need:
- *Mind Over Markets* — James Dalton (recommended)
- *CME Group Market Profile Handbook* (recommended)
- Any other Market Profile or trading books you own

See [`skills/market-profile/resources/SETUP.md`](skills/market-profile/resources/SETUP.md) for the full guide.

### 5. Build the RAG Knowledge Base

```bash
# Build both text + vision databases (recommended, takes ~15-20 min)
python skills/market-profile/rag/reindex_rag.py --all

# OR: Text only (faster, ~2 min)
python skills/market-profile/rag/setup_rag.py
```

---

## 📈 Usage

### During Market Hours (09:15 – 15:30 IST)

```bash
python fetch_live_today.py
```

**Console output includes:**
- Developing POC, VAH, VAL
- Initial Balance (IB) range and extensions
- Rotation Factor, LVN levels
- Full TPO letter profile with annotations
- Opening analysis vs. previous day's Value Area

### After Market Close (15:30+ IST)

```bash
python tpo_mp_eod_v2.py
```

**Files generated:**
- `market_data.txt` — Last 10–12 days of structured TPO data
- `nifty_tpo_plot.png` — Visual multi-day TPO chart

### Query the RAG Knowledge Base

```bash
# Hybrid search — text + vision (recommended)
python skills/market-profile/rag/query_unified.py "what is a trend day" --mode hybrid --results 5

# Text search only
python skills/market-profile/rag/query_rag.py "value area rejection setup"

# Vision search — finds chart diagrams
python skills/market-profile/rag/query_rag_vision.py "P-shape profile"
```

### Re-index After Adding New Books

```bash
# After adding a new PDF
python skills/market-profile/rag/reindex_rag.py --all

# After editing markdown notes only
python skills/market-profile/rag/reindex_rag.py

# Check current status
python skills/market-profile/rag/reindex_rag.py --check
```

---

## 🏛️ AMT Concepts Covered

| Concept | Description |
|---------|-------------|
| **Value Area (VA)** | Price range where 70% of TPOs traded |
| **POC** | Point of Control — price with most activity |
| **VAH / VAL** | Value Area High / Low |
| **Initial Balance (IB)** | First-hour range — key daily reference |
| **Rotation Factor** | Net directional rotations — momentum gauge |
| **LVN** | Low Volume Node — fast-move zones |
| **Single Prints** | OTF footprint at extremes |
| **Excess / Tails** | 3+ TPOs at extreme — strong rejection |

### Day Types Detected

| Type | Characteristics |
|------|----------------|
| 📈 Trend Day | Strong directional, single prints throughout |
| 📊 Normal Day | Bell-shaped, balanced |
| 📉 Normal Variation | Slight IB extension, balanced otherwise |
| ↔️ Neutral Day | Very small range, indecision |
| 🔀 Double Distribution | Two separate value areas |
| 🅿️ P-Shape | Short covering, weak upper close |
| 🅱️ b-Shape | Long liquidation, weak lower close |

---

## ⚙️ RAG Models Used

| Database | Model | Purpose |
|----------|-------|---------|
| Text RAG | `BAAI/bge-large-en-v1.5` | Concepts, definitions, explanations |
| Vision RAG | `ColQwen2-v1.0` | Charts, diagrams, profile shapes |

**Hardware requirement:** ~4GB VRAM for Vision RAG (ColQwen2)

---

## ⚠️ Important Notes

1. **PDFs are NOT included** — copyrighted material. Source your own copies.
2. **ChromaDB is NOT included** — run `reindex_rag.py --all` to build it locally.
3. Requires **Windows** (paths are hardcoded for Windows; adjust for Linux/Mac).
4. Data sourced via `yfinance` — requires internet connection during script execution.

---

## 📄 License

MIT License — free to use, modify, and share with attribution.

---

## 🙏 Credits

- **Author:** [beinghorizontal](https://github.com/beinghorizontal) — [@quantext on YouTube](https://www.youtube.com/@quantext)
- **Concepts:** James Dalton — *Mind Over Markets*
- **Market Profile Methodology:** CME Group
