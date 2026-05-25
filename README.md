# 🔩 Hardware AI Procurement Assistant

> A real-time RAG (Retrieval Augmented Generation) agent that searches the web, vectorizes content, and answers hardware procurement questions using fully local, open-source AI.

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-green?style=flat-square&logo=fastapi)
![Ollama](https://img.shields.io/badge/Ollama-llama3.2-orange?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-purple?style=flat-square)

---

## What is this?

Most AI assistants are limited to their training data. This agent is different — it **searches the live web** on demand, converts the results into vectors, stores them in memory, and uses a **local LLM** to generate grounded answers with source citations and conversation history.

No OpenAI. No paid APIs. Runs entirely on your machine.

---

## Demo Flow

```
Topic:    "NVIDIA H100 GPU pricing 2025"
Question: "What does the H100 cost and where can I buy it?"

→ Agent searches 5 web pages via Firecrawl
→ Splits content into 250-word chunks
→ Embeds chunks using Sentence Transformers
→ Retrieves top 5 most relevant chunks via cosine similarity
→ Feeds chunks + question + conversation history to local llama3.2
→ Returns answer with source URLs & updates memory
```

---

## Tech Stack

| Layer | Tool | Purpose |
|---|---|---|
| Web Search | [Firecrawl](https://firecrawl.dev) | Search & scrape live web pages |
| Embeddings | `all-MiniLM-L6-v2` | Convert text to vectors locally |
| Vector Store | NumPy cosine similarity | In-memory semantic search |
| LLM | Ollama + `llama3.2` | Generate answers locally |
| API Server | FastAPI + Uvicorn | REST API with conversation history |
| Web UI | HTML / CSS / JS | Interactive chat interface (no framework) |
| CLI | Rich + Python | Interactive terminal version |
| Tunneling | pyngrok | Expose server to the internet |

**All free. All open-source. No data leaves your machine except the Firecrawl search query.**

---

## Project Structure

```
web-pull/
│
├── api_server.py          # FastAPI backend — core of the project
├── rag_agent.py           # Standalone interactive CLI version
├── tunnel.py              # Public tunnel tool using ngrok
│
├── static/
│   └── index.html         # Premium HTML chat frontend
│
├── .env.example           # Environment variable template
├── requirements.txt       # All Python dependencies
└── README.md
```

---

## Prerequisites

Before you start, make sure these are installed:

- **Python 3.10+** → [python.org](https://python.org)
- **Ollama** → [ollama.com](https://ollama.com/download)
- **Firecrawl API key** (free tier works) → [firecrawl.dev](https://firecrawl.dev)
- **Git** → [git-scm.com](https://git-scm.com)

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/web-pull.git
cd web-pull
```

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
pip install pyngrok
```

### 3. Set up environment variables

```bash
# Copy the example file
cp .env.example .env
```

Open `.env` and fill in your values:

```env
FIRECRAWL_API_KEY=fc-your-key-here
OLLAMA_MODEL=llama3.2
EMBED_MODEL=all-MiniLM-L6-v2
CHUNK_SIZE=250
CHUNK_OVERLAP=40
TOP_K=5
SEARCH_LIMIT=5
```

Get your free Firecrawl key at [firecrawl.dev](https://firecrawl.dev) → Sign up → Dashboard → API Keys.

### 4. Pull the AI model

```bash
# Pull llama3.2 (about 2.0GB download, one time only)
ollama pull llama3.2
```

---

## Running the Project

You need **two terminals open** at the same time.

### Terminal 1 — Start Ollama

```bash
ollama serve
```

Keep this running. This is the local AI server.

### Terminal 2 — Start the API server

```bash
python api_server.py
```

You should see:
```
INFO: Loading embedding model: all-MiniLM-L6-v2…
INFO: Firecrawl client ready
INFO: Ollama model: llama3.2
INFO: ✓ All components loaded. API is ready.
INFO: Uvicorn running on http://0.0.0.0:8000
```

### Open the Frontend UI

Open `static/index.html` directly in your browser — that's it. The HTML client is standalone and connects to the FastAPI backend at `http://localhost:8000`.

---

## API Endpoints

Base URL: `http://localhost:8000`

### `GET /health`
Check if the server is alive.
```json
{"status": "ok", "model": "llama3.2", "embed": "all-MiniLM-L6-v2"}
```

### `GET /info`
Vector store statistics.
```json
{
  "num_chunks": 47,
  "num_sources": 5,
  "sources": ["https://..."],
  "embed_model": "all-MiniLM-L6-v2"
}
```

### `POST /search`
Crawl a topic and index it into the knowledge base.
```json
// Request
{"topic": "NVIDIA GPU prices 2025", "limit": 5}
```

### `POST /query`
Ask a question against the stored knowledge base (includes conversation history).
```json
// Request
{"question": "Best GPU for deep learning?", "top_k": 5}
```

### `POST /search-and-ask` ⭐
One-shot endpoint — search the web, index, and answer in a single call.
```json
// Request
{
  "topic": "NVIDIA H100 procurement",
  "question": "How much does the H100 cost?",
  "limit": 5,
  "top_k": 5
}
```

### `GET /history`
Get conversation memory history.

### `DELETE /clear-history`
Clear chat memory without wiping the knowledge base.

### `DELETE /reset`
Clear the entire vector store knowledge base.

---

## Interactive API Docs

FastAPI generates a full interactive UI automatically. While the server is running, go to:

```
http://localhost:8000/docs
```

You can test every endpoint directly in the browser.

---

## Public Sharing (Tunneling)

To share your running backend server with someone outside your network or test it remotely:

1. Make sure `api_server.py` is running.
2. In a separate terminal, run:
   ```bash
   python tunnel.py
   ```
3. Copy the public URL generated (e.g. `https://a1b2c3.ngrok-free.app`). Now you can share it, and all endpoints like `/docs` will work publicly!

---

## Interactive CLI Version

If you prefer to run inside a terminal rather than a browser:

```bash
python rag_agent.py
```

Commands inside the CLI:
```
/search GPU hardware 2025   ← crawl & index a topic
/info                        ← show knowledge base stats
/quit                        ← exit
What is the best GPU?        ← any plain text queries the KB
```

---

## How RAG Works

```
┌─────────────────────────────────────────────────────┐
│                    RAG Pipeline                      │
│                                                      │
│  1. SEARCH    topic → Firecrawl → 5 web pages        │
│                                                      │
│  2. CHUNK     pages → 250-word overlapping chunks    │
│                                                      │
│  3. EMBED     chunks → vectors (384 numbers each)    │
│               using all-MiniLM-L6-v2                 │
│                                                      │
│  4. STORE     vectors → NumPy matrix in memory       │
│                                                      │
│  5. RETRIEVE  question → vector → cosine similarity  │
│               → top 5 most relevant chunks           │
│                                                      │
│  6. GENERATE  chunks + question + history → Ollama   │
│               → grounded answer with citations       │
└─────────────────────────────────────────────────────┘
```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `Cannot reach Ollama` | Run `ollama serve` in a separate terminal |
| `FIRECRAWL_API_KEY not set` | Check your `.env` file |
| `Model not found` | Run `ollama pull llama3.2` |
| `Module not found` | Run `pip install -r requirements.txt` |
| Frontend shows "Server Offline" | Make sure `python api_server.py` is running |
| Slow first response | Normal — embedding model loads on first use |

---

## License

MIT — free to use, modify, and distribute.
