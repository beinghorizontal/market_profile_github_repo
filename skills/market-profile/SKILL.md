---
name: market-profile-analyzer
description: High-precision Market Profile and TPO analysis for Nifty using Auction Market Theory principles with RAG-enhanced knowledge retrieval.
keywords: [Nifty, TPO, Market Profile, POC, Value Area, VAH, VAL, Rotation Factor, Initial Balance, IBR, LVN, Order Flow, Auction Market Theory, Day Types, RAG]
---

# Market Profile Analysis Skill (RAG-Enhanced)

This skill enables comprehensive Time Price Opportunity (TPO) Market Profile analysis for Nifty futures/index using Auction Market Theory (AMT) principles from James Dalton's "Mind Over Markets."

**NEW:** This skill now integrates a RAG (Retrieval Augmented Generation) knowledge base for accurate, book-referenced analysis.

---

## 🤖 AI Agent Instructions

**When the user asks you to use this skill, follow these rules:**

### Common User Requests → Agent Actions

| User Says | Agent Should Do |
|-----------|-----------------|
| "Analyze today's market profile" (before 15:30 IST) | Run `fetch_live_today.py` for developing profile → Read console output → Query RAG → Synthesize |
| "Analyze today's market profile" (after 15:30 IST) | Run `tpo_mp_eod_v2.py` for completed session → Read outputs → Query RAG → Synthesize |
| "Fetch live data" / "Current market" / "Today's data" | Run `fetch_live_today.py` → Read console output → Analyze developing profile |
| "Update the RAG" / "Re-index RAG" | Run `"D:\anaconda\envs\market-profile\python.exe" -u "D:\anaconda\envs\market-profile\Scripts\skills\market-profile\rag\reindex_rag.py" --all` |
| "I added a new PDF" | Run `"D:\anaconda\envs\market-profile\python.exe" -u "D:\anaconda\envs\market-profile\Scripts\skills\market-profile\rag\reindex_rag.py" --all` |
| "I updated a markdown file" | Run `"D:\anaconda\envs\market-profile\python.exe" -u "D:\anaconda\envs\market-profile\Scripts\skills\market-profile\rag\reindex_rag.py"` |
| "What is [concept]?" | Run `"D:\anaconda\envs\market-profile\python.exe" -u "D:\anaconda\envs\market-profile\Scripts\skills\market-profile\rag\query_unified.py" "[concept]" --mode hybrid` |
| "Check RAG status" | Run `"D:\anaconda\envs\market-profile\python.exe" -u "D:\anaconda\envs\market-profile\Scripts\skills\market-profile\rag\reindex_rag.py" --check` |

### Execution Rules

1. **Always use the Terminal Execution Protocol** (see below) for Windows compatibility
2. **Poll for completion** when running long scripts (reindex takes 10-15 minutes)
3. **Use unbuffered output** (`-u` flag) for all Python scripts

---

## 🚀 Quick Start Workflow
 The central topic should be the name of the skill that we have given which is Market Profile Analyzer skill.
**ALWAYS follow these steps in order:**

### ⏰ Step 0: Determine Which Script to Use (CRITICAL)

Check the current time to decide the correct workflow:

| Current Time (IST) | Market Status | Script to Use | Reason |
|--------------------|---------------|---------------|--------|
| **09:15 – 15:30** | 🟢 Market Open | `fetch_live_today.py` | Gets developing intraday profile for the current session |
| **After 15:30** | 🔴 Market Closed | `tpo_mp_eod_v2.py` | Gets complete end-of-day profile with full session data |
| **Before 09:15** | ⚪ Pre-market | `tpo_mp_eod_v2.py` | Gets previous session's completed data |

> **Rule:** If the user asks about "today" or "current market" and it's between 09:15–15:30 IST, ALWAYS use `fetch_live_today.py`.
> The EOD script (`tpo_mp_eod_v2.py`) explicitly excludes today's data when run before market close.

---

### 🟢 Path A: Live Session (Market Open — 09:15 to 15:30 IST)

#### Step 1: Fetch Live Developing Profile

```python
# Fetch today's live intraday data and compute developing market profile
D:\anaconda\envs\market-profile\python.exe -u "D:\anaconda\envs\market-profile\Scripts\fetch_live_today.py"
```

**Console output includes:**
- Today's OHLC, Range, developing POC/VAH/VAL
- Initial Balance (IB) range and extensions
- Rotation Factor
- LVN levels
- Full TPO letter profile with annotations (POC, VAH, VAL, IBH, IBL markers)
- Opening analysis vs. previous day's Value Area
- Previous day reference levels (yPOC, yVAH, yVAL)

**Important:** This script prints all data to the console (stdout). Read the terminal output directly — it does NOT write to `market_data.txt` or generate a chart PNG.

#### Step 2: Also Run EOD Script for Historical Context

You need the multi-day chart and historical data to get the complete picture of the market. Run the EOD script:

```python
D:\anaconda\envs\market-profile\python.exe -u "D:\anaconda\envs\market-profile\Scripts\tpo_mp_eod_v2.py"
```

This gives you the last 10-12 days in `market_data.txt` and `nifty_tpo_plot.png` (but excludes today).

#### Step 3: Query RAG for Context

```python
D:\anaconda\envs\market-profile\python.exe -u "D:\anaconda\envs\market-profile\Scripts\skills\market-profile\rag\query_unified.py" "YOUR QUERY HERE" --mode hybrid --results 5
```

#### Step 4: Synthesize Live Analysis

Combine the developing profile data with RAG-retrieved knowledge. For live sessions, focus on:
- **Opening type** (above/below/within yesterday's VA)
- **Developing day type** (trend, normal, b-shape, P-shape, etc.)
- **IB extensions** (which direction, if any)
- **OTF activity** (buying/selling tails, single prints)
- **Key levels to watch** for the rest of the session

---

### 🔴 Path B: After Market Close (After 15:30 IST)

#### Step 1: Generate End-of-Day Market Data

```python
# Execute this script to generate completed session data and chart
D:\anaconda\envs\market-profile\python.exe -u "D:\anaconda\envs\market-profile\Scripts\tpo_mp_eod_v2.py"
```

**Outputs generated:**
- `D:\anaconda\envs\market-profile\Scripts\market_data.txt` — Last 10-12 days of structured data
- `D:\anaconda\envs\market-profile\Scripts\nifty_tpo_plot.png` — Visual TPO chart

#### Step 2: Read the Data
Read both files to understand current market state:
- Open `market_data.txt` for numerical values (VAH, POC, VAL, IBR, LVN, Rotation Factor)
- View `nifty_tpo_plot.png` for visual profile shape analysis

#### Step 3: Query RAG for Context

```python
D:\anaconda\envs\market-profile\python.exe -u "D:\anaconda\envs\market-profile\Scripts\skills\market-profile\rag\query_unified.py" "YOUR QUERY HERE" --mode hybrid --results 5
```

#### Step 4: Synthesize Analysis
Combine completed session data with RAG-retrieved knowledge to provide expert-level analysis.

---

## 📁 Terminal Execution Protocol (CRITICAL)

To prevent silent execution failures, ALWAYS follow this protocol:

### 1. Interactive Shell Method (Required for Windows)

- **Step A**: Call `run_command` with `CommandLine="cmd"` to open a persistent shell
- **Step B**: Use `send_command_input` with the resulting `CommandId` to type the command
- **Step C**: Include a newline `\n` at the end to trigger execution
- **Step D**: Use `command_status` (Wait: 5s) to capture output

### 2. Python Execution Standards
- **Interpreter Path**: `D:\anaconda\envs\market-profile\python.exe`
- **Always use `-u` flag**: For unbuffered output
- **Use absolute paths**: Always specify full paths to scripts

### 3. File Locations

| File | Path | When to Use |
|------|------|-------------|
| **Live Session Script** | `D:\anaconda\envs\market-profile\Scripts\fetch_live_today.py` | Market open (09:15–15:30 IST) |
| **EOD TPO Script** | `D:\anaconda\envs\market-profile\Scripts\tpo_mp_eod_v2.py` | After market close (15:30+ IST) |
| Market Data (EOD) | `D:\anaconda\envs\market-profile\Scripts\market_data.txt` | Generated by EOD script |
| TPO Chart (EOD) | `D:\anaconda\envs\market-profile\Scripts\nifty_tpo_plot.png` | Generated by EOD script |
| RAG Query | `D:\anaconda\envs\market-profile\Scripts\skills\market-profile\rag\query_unified.py` | Any time |

---

## 🔍 RAG Knowledge Base Integration

The RAG system provides instant access to Market Profile expertise from: 
- **CME Market Profile Handbook** (346 pages)
- **Mind Over Markets** by James Dalton (370 pages)
- **Custom reference notes** (markdown files in `resources/`)

### RAG Database Models

| Database | Model | Location | Best For |
|----------|-------|----------|----------|
| **Text RAG** | `BAAI/bge-large-en-v1.5` | `rag/chroma_db/` | Concepts, definitions, written explanations |
| **Vision RAG** | `ColQwen2-v1.0` | `rag/chroma_db_vision/` | Charts, diagrams, profile shapes |

### RAG Query Commands

```bash
# Text search only (fastest)
python rag/query_rag.py "What is a trend day?"

# Vision search only (finds charts)
python rag/query_rag_vision.py "P-shape profile diagram"

# Hybrid search (recommended for analysis)
python rag/query_unified.py "initial balance breakout" --mode hybrid --results 5
```

### When to Query RAG

Query the RAG database when you need to:
1. **Classify a day type** → `"trend day characteristics"`
2. **Explain a concept** → `"what is other timeframe activity"`
3. **Identify setups** → `"value area rejection setup"`
4. **Validate analysis** → `"P-shape profile formation"`
5. **Find book references** → `"excess at highs meaning"`

---

## 📊 Complete Analysis Workflow

### Phase 1: Data Collection

**If market is OPEN (09:15–15:30 IST):**

1. **Execute Live Script**
   ```
   D:\anaconda\envs\market-profile\python.exe -u "D:\anaconda\envs\market-profile\Scripts\fetch_live_today.py"
   ```

2. **Read console output** for developing profile:
   - Today's OHLC, Range, POC, VAH, VAL
   - IB Range and extensions (up/down)
   - Rotation Factor, LVN levels
   - TPO letter profile with markers
   - Opening analysis vs. previous day's VA

3. *(Optional)* Also run EOD script for historical chart/context (excludes today)

**If market is CLOSED (after 15:30 IST):**

1. **Execute EOD Script**
   ```
   D:\anaconda\envs\market-profile\python.exe -u "D:\anaconda\envs\market-profile\Scripts\tpo_mp_eod_v2.py"
   ```

2. **Read market_data.txt** for numerical data:
   - Date, VAH, POC, VAL
   - Open, High, Low, Close
   - Daily Range, Rotation Factor
   - IBR High/Low, LVN levels

3. **View nifty_tpo_plot.png** for visual profile

### Phase 2: RAG-Enhanced Analysis

For each analytical question, query the RAG database:

| Analysis Task | RAG Query Example |
|---------------|-------------------|
| Day Type Classification | `"trend day vs normal variation characteristics"` |
| OTF Activity Detection | `"how to identify other timeframe buyers sellers"` |
| Value Area Interpretation | `"value area migration bullish bearish"` |
| Initial Balance Analysis | `"initial balance extension significance"` |
| Support/Resistance | `"POC as support resistance level"` |

### Phase 3: Profile Analysis Checklist

#### A. Day Type Classification
Query RAG: `"day type classification characteristics"`

| Day Type | Key Characteristics |
|----------|---------------------|
| **Trend Day** | One-sided, elongated profile; single prints; strong directional move |
| **Normal Day** | Bell-shaped, 80-100% of average range; balanced trading |
| **Normal Variation** | Slight extension beyond balance; 1-2 TPO prints outside VA |
| **Neutral Day** | Very small range; overlapping TPOs; indecision |
| **Double Distribution** | Two separate value areas; failed auction |
| **P-Shape** | Short covering rally; weak close relative to range |
| **b-Shape** | Long liquidation; weak close; selling pressure |

#### B. Value Area Analysis
Query RAG: `"value area analysis migration"`

- **Value Migration**: Compare today's VA to yesterday's
  - Higher: Bullish sentiment
  - Lower: Bearish sentiment
  - Overlapping: Balance/consolidation
  
- **POC Position**: Where is POC relative to previous days?
  - Rising POC = accumulation
  - Falling POC = distribution

#### C. Initial Balance (IBR) Analysis
Query RAG: `"initial balance range extension meaning"`

- **IBR Extension Up**: Buyers in control, OTF buying
- **IBR Extension Down**: Sellers in control, OTF selling
- **No Extension**: Day timeframe in control, balanced market

#### D. Other Timeframe (OTF) Activity
Query RAG: `"other timeframe activity detection signs"`

Look for:
- Single prints (one-time prints at extremes)
- Buying/Selling tails (3+ TPOs at extreme)
- Failed auctions at VA boundaries
- Excess at highs/lows

#### E. Rotation Factor Interpretation
- **Positive RF (> +50)**: Bullish short-term momentum
- **Negative RF (< -50)**: Bearish short-term momentum
- **Near zero**: Balanced/rotational trading

---

## 📝 Output Requirements

### During Market Hours (Before 15:30 IST)

1. **Opening Analysis**
   - Where did market open relative to previous VA?
   - Initial Balance range and any extensions
   
2. **Current Profile Shape**
   - Developing day type
   - Current POC and VA levels
   
3. **Key Levels to Watch**
   - Immediate support/resistance from POC, VAH, VAL
   - IBR extension targets
   
4. **OTF Activity Assessment**
   - Any signs of institutional participation?
   - Who's in control: day timeframe or OTF?

### After Market Close (15:30 IST onwards)

1. **Day Type Classification** with RAG-backed reasoning

2. **Value Area Summary**
   - VAH, POC, VAL with comparison to prior day
   - Value migration direction
   
3. **POC vs Close Analysis**
   - Close above POC = bullish undertone
   - Close below POC = bearish undertone
   
4. **OTF Activity Summary**
   - Where did OTF traders enter/exit?
   - Single prints, tails, excess
   
5. **Key Support/Resistance**
   - Top 3-5 levels to watch for next session
   
6. **Market Structure Assessment**
   - Is market in balance or imbalance?
   - Expected behavior for next session

---

## 🎯 RAG Query Best Practices

### Effective Query Patterns

| Intent | Good Query | Poor Query |
|--------|------------|------------|
| Definition | "What is a trend day in market profile" | "trend day" |
| Identification | "How to identify other timeframe buyers" | "OTF" |
| Interpretation | "POC above VAH meaning significance" | "POC" |
| Setup | "Value area rejection entry setup" | "setup" |

### Query Workflow Template

When analyzing the market profile:

```
1. READ market_data.txt → Get numerical data
2. VIEW nifty_tpo_plot.png → Observe profile shape
3. QUERY RAG → "day type classification for [observed pattern]"
4. QUERY RAG → "[specific concept you need to explain]"
5. SYNTHESIZE → Combine live data + RAG knowledge → Analysis
```

---

## 🔧 Updating the RAG Knowledge Base

### When You Add New Documents

If you add a new PDF or update markdown files in `resources/`, you need to re-index for the changes to take effect.

### Document Locations

| Document Type | Location | Indexed By |
|---------------|----------|------------|
| **PDF files** | `skills/market-profile/resources/` | Text RAG + Vision RAG |
| **Markdown files** | `skills/market-profile/resources/` | Text RAG only |

### Workflow: Adding a New PDF

```bash
# Step 1: Place your PDF in the resources folder
# Copy your PDF to: D:\anaconda\envs\market-profile\Scripts\skills\market-profile\resources\

# Step 2: Re-index both text and vision databases
"D:\anaconda\envs\market-profile\python.exe" -u "D:\anaconda\envs\market-profile\Scripts\skills\market-profile\rag\reindex_rag.py" --all

# This will:
# - Backup existing databases
# - Re-extract text from all PDFs (text RAG)
# - Re-render all PDF pages to images (vision RAG)
# - Re-embed everything with the new models
```

**Time estimate:** ~15-20 minutes for a 300-page PDF

### Workflow: Updating Markdown Files Only

```bash
# If you only edited/added markdown files (no new PDFs):
"D:\anaconda\envs\market-profile\python.exe" -u "D:\anaconda\envs\market-profile\Scripts\skills\market-profile\rag\reindex_rag.py"

# This re-indexes text RAG only (much faster, ~2 minutes)
```

### Quick Reference Commands

| Task | Command |
|------|---------|
| **Check current status** | `python rag/reindex_rag.py --check` |
| **Re-index text only** (markdown/PDF text) | `python rag/reindex_rag.py` |
| **Re-index vision only** (PDF pages as images) | `python rag/reindex_rag.py --vision` |
| **Re-index everything** (recommended after adding PDF) | `python rag/reindex_rag.py --all` |

### Supported File Types

| Format | Text RAG | Vision RAG | Notes |
|--------|----------|------------|-------|
| `.pdf` | ✅ Extracts text | ✅ Renders pages | Full support |
| `.md` | ✅ Full content | ❌ N/A | Markdown notes |
| `.txt` | ❌ Not indexed | ❌ N/A | Convert to .md |
| Images | ❌ N/A | ❌ Only from PDF | Embed in PDF first |

### Example: Adding a New Trading Book

```bash
# 1. Copy PDF to resources folder
copy "C:\Downloads\New_Trading_Book.pdf" "D:\anaconda\envs\market-profile\Scripts\skills\market-profile\resources\"

# 2. Re-index everything
"D:\anaconda\envs\market-profile\python.exe" -u "D:\anaconda\envs\market-profile\Scripts\skills\market-profile\rag\reindex_rag.py" --all

# 3. Verify the new document is indexed
"D:\anaconda\envs\market-profile\python.exe" -u "D:\anaconda\envs\market-profile\Scripts\skills\market-profile\rag\reindex_rag.py" --check
```

### ⚠️ Important Notes

1. **Backups are automatic**: The reindex script creates timestamped backups in `rag/backups/`
2. **Don't interrupt**: Let the re-indexing complete fully to avoid corrupted databases
3. **VRAM requirement**: Vision RAG needs ~4GB VRAM (ColQwen2 model)
4. **Model cache**: Models are cached on E: drive SSD for fast loading

---

## 📚 Reference Materials

### Indexed in RAG

| Source | Pages/Chunks | Content |
|--------|--------------|---------|
| CME Market Profile Handbook | 346 pages | Official CME reference |
| Mind Over Markets (Dalton) | 370 pages | Authoritative AMT text |
| Custom markdown notes | 23 chunks | Your personal playbook |

### Resource Files

| File | Purpose |
|------|---------|
| `resources/auction_market_theory_concepts.md` | Core AMT principles |
| `resources/day_types_detailed.md` | Day type classification |
| `resources/otf_detection_rules.md` | OTF activity detection |
| `resources/value_area_playbook.md` | VA interpretation |
| `resources/trade_setups.md` | Specific setups |
| `resources/nifty_specific_notes.md` | Nifty-specific rules |

---

## 🎯 Quick Reference: AMT Core Concepts

| Concept | Definition | RAG Query |
|---------|------------|-----------|
| **Auction** | Market's process of discovering fair value | `"auction market theory price discovery"` |
| **Balance** | Market trading in a range; fair value established | `"balance area market profile"` |
| **Imbalance** | Directional move seeking new value | `"imbalance trend move market profile"` |
| **Responsive Activity** | Trading back into value; mean reversion | `"responsive vs initiative activity"` |
| **Initiative Activity** | Trading away from value; trend continuation | `"initiative activity breakout"` |
| **Value Area** | Price range where 70% of trading occurred | `"value area calculation 70%"` |
| **POC** | Point of Control; price with maximum TPO/volume | `"POC point of control significance"` |
| **Single Prints** | One-time prints indicating fast directional move | `"single prints market profile meaning"` |
| **Excess** | Tails at extremes showing rejection | `"excess tails market profile"` |

---

## 💡 Example Analysis Sessions

### Example A: Live Session (Market Open)

```python
# Step 1: Fetch today's developing profile
"D:\anaconda\envs\market-profile\python.exe" -u "D:\anaconda\envs\market-profile\Scripts\fetch_live_today.py"

# Step 2: (Optional) Get historical context
"D:\anaconda\envs\market-profile\python.exe" -u "D:\anaconda\envs\market-profile\Scripts\tpo_mp_eod_v2.py"

# Step 3: Query RAG for context on observed pattern
"D:\anaconda\envs\market-profile\python.exe" -u "D:\anaconda\envs\market-profile\Scripts\skills\market-profile\rag\query_unified.py" "opening above value area IB extension up" --mode hybrid --results 5

# Step 4: Read console output from fetch_live_today.py
# Step 5: Synthesize developing profile analysis with RAG context
```

### Example B: End-of-Day (Market Closed)

```python
# Step 1: Generate completed session data
"D:\anaconda\envs\market-profile\python.exe" -u "D:\anaconda\envs\market-profile\Scripts\tpo_mp_eod_v2.py"

# Step 2: Query RAG for context on observed pattern
"D:\anaconda\envs\market-profile\python.exe" -u "D:\anaconda\envs\market-profile\Scripts\skills\market-profile\rag\query_unified.py" "trend day with single prints characteristics" --mode hybrid --results 5

# Step 3: Read market_data.txt and nifty_tpo_plot.png
# Step 4: Synthesize analysis combining session data + RAG knowledge
```

**The AI assistant should always:**
1. Check the current time to determine which script to use (live vs EOD)
2. Generate fresh data first with the appropriate script
3. Query RAG to retrieve relevant Market Profile knowledge
4. Combine market data with RAG context for expert-level analysis
5. Cite which book/source the knowledge came from when relevant
