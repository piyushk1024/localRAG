# Local RAG App with Ollama

A fully local Retrieval-Augmented Generation (RAG) system powered by Ollama, LangChain, and Chroma.  
It ingests documents (TXT/PDF), stores embeddings in a local vector DB, and answers natural language queries, all without sending data to external APIs.

This project evolved from a simple CLI prototype into a full-featured app with registry management, evaluation metrics, and a Streamlit GUI.

---
Tested on RTX 4080 (16GB VRAM). Able to run both the encoder model and gemma3:12b-it-qat (Gemma 3 12 billion parameter) model on the GPU with a 8k context window.

With the sample query:
ollama.exe run --verbose gemma3:12b-it-qat "Write ~300 words about Apollo 13."

Benchmark stats:
total duration:       11.3111689s
load duration:        3.7776883s
prompt eval count:    38 token(s)
prompt eval duration: 272.5996ms
prompt eval rate:     139.40 tokens/s
eval count:           389 token(s)
eval duration:        7.2602775s
eval rate:            53.58 tokens/s


## Features

- Local and private: all computation runs locally with Ollama models.
- Multi-domain ingestion: organize documents into separate folders under `data/`.
- Incremental registry: tracks document hashes to avoid re-ingesting unchanged files.
- Dynamic retrieval: adjusts context size and chunk selection based on the document set.
- Evaluation with RAGAS: measure faithfulness, answer relevancy, and context recall.
- Streamlit GUI: tabs for ingestion, Q&A, registry inspection, and evaluation.

---

## Architecture

```
 ┌───────────────┐
 │   Documents   │   (.txt / .pdf)
 └───────┬───────┘
         │
         ▼
 ┌───────────────┐
 │   Ingestion   │  (split → embed → store in ChromaDB)
 └───────┬───────┘
         │
         ▼
 ┌───────────────┐
 │   Registry    │  (tracks doc keys and versions)
 └───────┬───────┘
         │
         ▼
 ┌───────────────┐
 │   Retrieval   │  (dynamic k / fetch_k / lambda)
 └───────┬───────┘
         │
         ▼
 ┌───────────────┐
 │   QA Chain    │  (map → reduce prompts with Ollama LLM)
 └───────────────┘
         │
   ┌─────┴─────┐
   ▼           ▼
 Streamlit UI   RAGAS Evaluation
```

---

## Getting Started

### Prerequisites
- Ollama installed locally
- Python 3.10+
- At least one model pulled in Ollama, for example:
  ```bash
  ollama pull mistral
  ```

### Installation
```bash
git clone https://github.com/yourusername/ollama-rag-app.git
cd ollama-rag-app
pip install -r requirements.txt
```

If you prefer environment variables, create a `.env` file:
```env
DATA_ROOT=./data
DB_ROOT=./db
REGISTRY_FILE=./registry.json
LLM_MODEL=mistral
EMBED_MODEL=mistral
CHUNK_SIZE=500
CHUNK_OVERLAP=50
MMR_K=8
MMR_FETCH_K=20
PER_SOURCE_MAX=4
LAMBDA_MULT=0.5
```

### Prepare you Docs
Place your documents according to subject matter in /Documents folder
Categorise according to (subject) domains
For example - Space -> Apollo13.pdf

### Run from CLI (required for first time ingestion)
```bash
python BasicRag.py
```

---
### Run the GUI
```bash
streamlit run ragGui.py
```



## Evaluation with RAGAS

Run a one-off evaluation:
```bash
python ragEvaluation.py
```

Scores are logged to `evaluation_scores.csv`:
- faithfulness
- answer_relevancy
- context_recall

---

## Evolution Timeline

1. Core CLI prototype: ingest and query via terminal.
2. Registry and versioning: stable doc keys and incremental updates.
3. Dynamic retrieval: smarter chunk selection for the context window.
4. Evaluation layer: RAGAS metrics with CSV logging.
5. GUI (Streamlit): tabs for Ingest, Ask, Registry, and Evaluate.
6. Refinements: purge vectors, registry tools, improved UX.

---

## Project Structure

```
BasicRag.py        # Core ingestion and RAG chain (CLI)
ragEvaluation.py   # Evaluation with RAGAS
ragGui.py          # Streamlit GUI (Ingest, Ask, Registry, Evaluate)
requirements.txt   # Dependencies
data/              # Place documents here (by domain)
db/                # Vector DB persistence
registry.json      # Document version tracking
```

---

## Potential future Roadmap

- Support more file types (CSV, DOCX).
- Expose retrieval knobs in the GUI.
- Docker packaging for simplified setup.
- Optional authentication for multi-user setups.

---

###

## AI usage disclosure
- Tools: ChatGPT, GitHub Copilot
- Scope: scaffolding, prompt ideas, error messages, comments, minor refactors
- Human review: every change reviewed and tested locally
- Safety: no secrets or client data pasted; licenses verified before commit


## License

MIT License. See LICENSE for details.
