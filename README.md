# RumorExplain

> A Retrieval-Augmented Generation (RAG) system for real-time claim verification, evidence retrieval, and misinformation analysis.

---

## Overview

RumorExplain is an end-to-end fact-checking application that combines semantic search, large language models, and propagation analysis to verify claims and explain why misinformation spreads. Users can submit any textual claim through an interactive Streamlit interface and receive a verdict (FAKE / REAL), supporting evidence from multiple sources, Twitter propagation statistics, and a psychological explanation of why people believe and share the claim.

---

## Features

- **Hybrid Evidence Retrieval** — Combines a FAISS vector index (FakeNewsNet + LIAR-2) with live DuckDuckGo web search for broad, up-to-date evidence coverage.
- **Semantic Search via Sentence Transformers** — Encodes claims and evidence using `all-MiniLM-L6-v2` to retrieve semantically similar articles rather than relying on keyword overlap.
- **LLM Verdict & Explanation** — Sends retrieved evidence to Groq's `llama-3.3-70b-versatile` model to produce a structured FAKE/REAL verdict with source-grounded reasoning.
- **Twitter15 Propagation Analysis** — Parses real tweet propagation trees to surface engagement metrics (total responses, retweets, unique users, spread duration, reply depth) for claims that exist in the Twitter15 dataset.
- **Psychological Explanation** — Generates a claim-specific explanation of cognitive biases (confirmation bias, illusory truth effect, social proof, etc.) that drive belief and sharing.
- **Conversational Follow-up** — Supports multi-turn chat about any verified claim, with full context (verdict, evidence, propagation, psychology) injected into the system prompt.
- **Interactive Streamlit UI** — Dark-themed, responsive interface with styled verdict cards, evidence panels, propagation stat cards, and a chat widget.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.12 |
| Data Processing | Pandas, NumPy |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) |
| Vector Search | FAISS (`IndexFlatL2`) |
| LLM Inference | Groq API (`llama-3.3-70b-versatile`) |
| Web Search | DuckDuckGo Search (`ddgs`) |
| Datasets | HuggingFace `datasets` (LIAR-2) |
| Frontend | Streamlit |
| Architecture | Retrieval-Augmented Generation (RAG) |

---

## Datasets

| Dataset | Description |
|---|---|
| **GossipCop** (FakeNewsNet) | Celebrity news articles labelled fake/real |
| **PolitiFact** (FakeNewsNet) | Political claim articles labelled fake/real |
| **LIAR-2** | Short political statements with fine-grained labels, loaded via HuggingFace |
| **Twitter15** | Source tweets + propagation trees + labels for rumor detection |

---

## Project Structure

```
GEN_AI Project/
├── app.py                  # Streamlit frontend
├── pipeline.py             # Core RAG pipeline (retrieval, LLM, propagation, psychology)
├── requirements.txt
├── data/
│   ├── claims.csv          # Preprocessed Twitter15 claims + labels
│   ├── gossipcop_fake.csv
│   ├── gossipcop_real.csv
│   ├── politifact_fake.csv
│   └── politifact_real.csv
├── models/
│   ├── faiss_index.bin     # Persisted FAISS index (built on first run)
│   └── evidence_texts.npy  # Corresponding evidence text array
├── rumdetect2017/
│   └── rumor_detection_acl2017/twitter15/
│       ├── source_tweets.txt
│       ├── label.txt
│       └── tree/           # Per-tweet propagation tree files
└── GenAI_project.ipynb     # Exploratory notebook
```

---

## Installation

```bash
# Clone the repo
git clone https://github.com/your-username/rumorexplain.git
cd rumorexplain

# Install dependencies
pip install -r requirements.txt
```

**requirements.txt**
```
streamlit>=1.35.0
groq>=0.9.0
ddgs>=6.0.0
faiss-cpu>=1.8.0
sentence-transformers>=3.0.0
numpy>=1.26.0
pandas>=2.2.0
datasets>=2.20.0
```

---

## Configuration

Set your Groq API key as an environment variable before running:

```bash
export GROQ_API_KEY=your_groq_api_key_here
```

---

## Usage

### Run the Streamlit App

```bash
streamlit run app.py
```

On first launch, the pipeline will:
1. Load FakeNewsNet CSVs and the LIAR-2 dataset from HuggingFace.
2. Generate embeddings for all documents using Sentence Transformers.
3. Build and save a FAISS index to `models/faiss_index.bin`.

Subsequent runs load the persisted index directly, skipping the build step.

### Run the Pipeline Directly

```python
from pipeline import verify_claim

result = verify_claim("Drinking bleach cures COVID-19")

print(result["verdict"])          # "FAKE"
print(result["explanation"])      # Source-grounded reasoning
print(result["psych_explanation"])# Cognitive bias analysis
print(result["propagation"])      # Twitter spread stats (if available)
```

### Evaluate on Twitter15

```python
from pipeline import evaluate

accuracy = evaluate(n_samples=50)
# Prints per-sample predictions and overall accuracy
```

---

## Pipeline Architecture

```
User Claim
    │
    ├── FAISS Retrieval (Sentence Transformers → vector similarity)
    │       └── FakeNewsNet (GossipCop + PolitiFact) + LIAR-2
    │
    ├── Web Retrieval (DuckDuckGo live search)
    │
    ├── LLM Verdict (Groq / Llama-3.3-70B)
    │       └── Prompt: claim + retrieved evidence → FAKE/REAL + explanation
    │
    ├── Propagation Analysis (Twitter15 tree files)
    │       └── BFS depth, spread duration, unique users, retweet count
    │
    └── Psychological Explanation (Groq / Llama-3.3-70B)
            └── Cognitive bias analysis conditioned on verdict + propagation stats
```

---

---

## Limitations

- FakeNewsNet articles are from 2016–2018; very recent claims rely solely on live web search.
- Propagation analysis is limited to claims in the Twitter15 dataset (~1,200 claims).
- LLM verdicts may be inconsistent on highly ambiguous claims with conflicting evidence.
- LIAR-2 loading requires an internet connection on the first run.

---

## License

This project was developed for academic purposes. Datasets (FakeNewsNet, LIAR-2, Twitter15) are subject to their respective original licenses.
