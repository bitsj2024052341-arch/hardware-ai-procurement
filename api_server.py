#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════╗
║     Hardware AI Procurement Agent — REST API Server          ║
║     FastAPI + Firecrawl + Sentence-Transformers + Ollama     ║
╚══════════════════════════════════════════════════════════════╝

Endpoints:
  POST /search          — crawl & index web content on a topic
  POST /query           — RAG query against the knowledge base
  POST /search-and-ask  — one-shot: search then immediately answer
  GET  /info            — vector store stats
  GET  /health          — server health check
  DELETE /reset         — clear the knowledge base
  GET  /history         — conversation history
  DELETE /clear-history — wipe conversation memory

Run:
  uvicorn api_server:app --host 0.0.0.0 --port 8000 --reload

Docs:
  http://localhost:8000/docs

Requires:
  ollama serve          (in a separate terminal)
  pip install -r requirements.txt
"""

import os
import re
import time
import logging
import numpy as np
from pathlib import Path
from typing import Optional
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent

# ── Optional: load .env file ─────────────────────────────────────────────────
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(name)s  %(message)s",
)
log = logging.getLogger("rag-api")

# ── Config from environment ──────────────────────────────────────────────────
FIRECRAWL_API_KEY = os.getenv("FIRECRAWL_API_KEY", "")
OLLAMA_MODEL      = os.getenv("OLLAMA_MODEL", "llama3.2")
EMBED_MODEL       = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")
CHUNK_SIZE        = int(os.getenv("CHUNK_SIZE", "250"))
CHUNK_OVERLAP     = int(os.getenv("CHUNK_OVERLAP", "40"))
TOP_K             = int(os.getenv("TOP_K", "5"))
SEARCH_LIMIT      = int(os.getenv("SEARCH_LIMIT", "5"))


# ══════════════════════════════════════════════════════════════════════════════
#  VECTOR STORE — in-memory NumPy cosine similarity
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class Chunk:
    """A single text chunk with its embedding vector."""
    text:   str
    source: str
    title:  str = ""
    vector: Optional[np.ndarray] = field(default=None, repr=False)


class VectorStore:
    """Embeds, stores, and retrieves text chunks using cosine similarity."""

    def __init__(self):
        from sentence_transformers import SentenceTransformer
        log.info("Loading embedding model: %s", EMBED_MODEL)
        self.model   = SentenceTransformer(EMBED_MODEL)
        self.chunks: list[Chunk] = []
        self.matrix: Optional[np.ndarray] = None
        self.sources: set[str] = set()

    # ── Chunking ──────────────────────────────────────────────────────────────
    @staticmethod
    def _chunk(text: str, source: str, title: str) -> list[Chunk]:
        """Split text into overlapping word-level chunks."""
        words = text.split()
        step  = max(1, CHUNK_SIZE - CHUNK_OVERLAP)
        chunks = []
        for i in range(0, len(words), step):
            segment = " ".join(words[i : i + CHUNK_SIZE])
            if len(segment.strip()) > 60:                     # skip tiny tail
                chunks.append(Chunk(text=segment, source=source, title=title))
        return chunks

    # ── Add documents ─────────────────────────────────────────────────────────
    def add(self, docs: list[dict]) -> int:
        """Chunk, embed, and store new documents. Skips already-indexed URLs."""
        new_chunks: list[Chunk] = []
        for doc in docs:
            if doc["source"] in self.sources:
                log.info("Skipping already-indexed URL: %s", doc["source"])
                continue
            new_chunks.extend(
                self._chunk(doc["text"], doc["source"], doc.get("title", ""))
            )
            self.sources.add(doc["source"])

        if not new_chunks:
            return 0

        # Embed in batches of 32
        vectors = self.model.encode(
            [c.text for c in new_chunks],
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=32,
        )
        for chunk, vec in zip(new_chunks, vectors):
            chunk.vector = vec

        self.chunks.extend(new_chunks)
        # Rebuild the matrix for fast dot-product retrieval
        self.matrix = np.array(
            [c.vector for c in self.chunks], dtype=np.float32
        )
        log.info("Added %d chunks from %d new sources", len(new_chunks),
                 len({c.source for c in new_chunks}))
        return len(new_chunks)

    # ── Query ─────────────────────────────────────────────────────────────────
    def query(self, q: str, top_k: int = TOP_K) -> list[dict]:
        """Embed query and return top-k chunks by cosine similarity."""
        if self.matrix is None:
            return []
        q_vec  = self.model.encode([q], normalize_embeddings=True)[0]
        scores = self.matrix @ q_vec                          # cosine sim
        idx    = np.argsort(scores)[::-1][:top_k]
        return [
            {
                "text":   self.chunks[i].text,
                "source": self.chunks[i].source,
                "title":  self.chunks[i].title,
                "score":  round(float(scores[i]), 4),
            }
            for i in idx
        ]

    # ── Reset ─────────────────────────────────────────────────────────────────
    def reset(self):
        """Clear all stored data."""
        self.chunks.clear()
        self.sources.clear()
        self.matrix = None
        log.info("Vector store reset")

    # ── Stats ─────────────────────────────────────────────────────────────────
    @property
    def stats(self) -> dict:
        return {
            "num_chunks":  len(self.chunks),
            "num_sources": len(self.sources),
            "sources":     list(self.sources),
            "embed_model": EMBED_MODEL,
        }


# ══════════════════════════════════════════════════════════════════════════════
#  WEB SEARCHER (Firecrawl)
# ══════════════════════════════════════════════════════════════════════════════

class WebSearcher:
    """Searches the web via Firecrawl and returns cleaned markdown documents."""

    def __init__(self):
        if not FIRECRAWL_API_KEY:
            raise RuntimeError("FIRECRAWL_API_KEY env var is not set")
        from firecrawl import FirecrawlApp
        from firecrawl.v2.types import ScrapeOptions
        self._ScrapeOptions = ScrapeOptions
        self.app = FirecrawlApp(api_key=FIRECRAWL_API_KEY)
        log.info("Firecrawl client ready")

    @staticmethod
    def is_available() -> bool:
        return bool(FIRECRAWL_API_KEY)

    def search(self, query: str, limit: int = SEARCH_LIMIT) -> list[dict]:
        """Search Firecrawl, scrape as markdown, clean, and return docs."""
        log.info("Firecrawl search: '%s'  limit=%d", query, limit)
        try:
            results = self.app.search(
                query,
                limit=limit,
                scrape_options=self._ScrapeOptions(
                    formats=["markdown"],
                    only_main_content=True,
                ),
            )
        except Exception as e:
            log.error("Firecrawl error: %s", e)
            raise HTTPException(status_code=502, detail=f"Firecrawl error: {e}")

        docs = []
        for r in (results.web or []):
            url   = getattr(r, "url",         "")
            title = getattr(r, "title",       "") or ""
            md    = getattr(r, "markdown",    None)
            desc  = getattr(r, "description", "") or ""
            text  = self._clean(md or desc)
            if text and len(text.split()) > 30:               # skip tiny pages
                docs.append({"text": text, "source": url, "title": title})

        log.info("Retrieved %d usable pages", len(docs))
        return docs

    @staticmethod
    def _clean(text: str) -> str:
        """Strip images, convert links to plain text, remove headings/code."""
        text = re.sub(r"!\[.*?\]\(.*?\)",      "",     text)  # images
        text = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", text)  # links → text
        text = re.sub(r"#{1,6}\s+",            "",     text)  # headings
        text = re.sub(r"`{1,3}[^`]*`{1,3}",   "",     text)  # code blocks
        text = re.sub(r"\n{3,}",               "\n\n", text)  # collapse blanks
        return text.strip()


# ══════════════════════════════════════════════════════════════════════════════
#  OLLAMA LLM
# ══════════════════════════════════════════════════════════════════════════════

class OllamaLLM:
    """Thin wrapper around a local Ollama model for RAG generation."""

    def __init__(self):
        import ollama as _ol
        self._ol   = _ol
        self.model = OLLAMA_MODEL

        # Check that the model is actually available locally
        try:
            available = [m.model for m in _ol.list().models]
            # Ollama sometimes reports "llama3.2:latest" — match prefix
            found = any(m.startswith(self.model) for m in available)
            if not found:
                log.warning(
                    "Model '%s' not found locally. Available models: %s",
                    self.model, available,
                )
            else:
                log.info("Ollama model ready: %s", self.model)
        except Exception as e:
            log.warning("Could not list Ollama models (is 'ollama serve' running?): %s", e)

    # ── MEMORY: updated signature to accept conversation history ──────────────
    def generate(self, query: str, chunks: list[dict], history: list[dict] | None = None) -> str:
        """Build a RAG prompt from chunks + conversation history and generate."""
        context = "\n\n---\n\n".join(
            f"[Source: {c['source']}]\n{c['text']}" for c in chunks
        )
        system = (
            "You are a Hardware AI Procurement Assistant. "
            "Answer ONLY from the provided context. "
            "If context is insufficient, say so. "
            "Always cite sources."
        )
        user = f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer:"

        # ── MEMORY: build messages array with history injected ─────────────────
        messages: list[dict] = [{"role": "system", "content": system}]
        if history:
            messages.extend(history)          # previous user/assistant turns
        messages.append({"role": "user", "content": user})

        try:
            resp = self._ol.chat(
                model=self.model,
                messages=messages,
            )
            return resp.message.content.strip()
        except Exception as e:
            log.error("Ollama error: %s", e)
            raise HTTPException(status_code=503, detail=f"LLM error: {e}")


# ══════════════════════════════════════════════════════════════════════════════
#  CONVERSATION MEMORY — rolling window of message pairs
# ══════════════════════════════════════════════════════════════════════════════

MAX_MEMORY_PAIRS: int = 10   # 10 pairs = 20 messages max


class ConversationMemory:
    """Stores conversation history as user/assistant message pairs.
    Keeps at most MAX_MEMORY_PAIRS pairs to avoid overloading the context window."""

    def __init__(self) -> None:
        self._messages: list[dict[str, str]] = []   # [{"role": ..., "content": ...}]
        self._last_topic: str = ""                   # MEMORY: last searched topic for follow-ups

    # ── MEMORY: save a Q&A pair ───────────────────────────────────────────────
    def add(self, question: str, answer: str) -> None:
        """Append a user/assistant pair, dropping oldest if over limit."""
        self._messages.append({"role": "user",      "content": question})
        self._messages.append({"role": "assistant", "content": answer})
        # Trim to MAX_MEMORY_PAIRS pairs (each pair = 2 messages)
        max_msgs = MAX_MEMORY_PAIRS * 2
        if len(self._messages) > max_msgs:
            self._messages = self._messages[-max_msgs:]
        log.info("Memory: %d messages stored", len(self._messages))

    @property
    def history(self) -> list[dict[str, str]]:
        """Return a copy of the full history."""
        return list(self._messages)

    @property
    def count(self) -> int:
        """Number of messages currently stored."""
        return len(self._messages)

    @property
    def last_topic(self) -> str:
        return self._last_topic

    @last_topic.setter
    def last_topic(self, value: str) -> None:
        self._last_topic = value

    def clear(self) -> None:
        """Wipe all history."""
        self._messages.clear()
        self._last_topic = ""
        log.info("Conversation memory cleared")


# ══════════════════════════════════════════════════════════════════════════════
#  APP STATE (singletons, initialized once at startup)
# ══════════════════════════════════════════════════════════════════════════════

class AppState:
    vector_store: VectorStore
    searcher: Optional[WebSearcher]
    llm: OllamaLLM
    memory: ConversationMemory               # ← MEMORY: added


state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize all components on startup, tear down on shutdown."""
    log.info("Starting RAG Agent API…")

    state.vector_store = VectorStore()

    try:
        state.searcher = WebSearcher()
    except RuntimeError as e:
        log.warning("⚠ WebSearcher disabled: %s", e)
        state.searcher = None

    state.llm = OllamaLLM()
    state.memory = ConversationMemory()       # ← MEMORY: initialized

    log.info("✓ All components loaded. API is ready.")
    yield
    log.info("Shutting down.")


# ══════════════════════════════════════════════════════════════════════════════
#  FASTAPI APP
# ══════════════════════════════════════════════════════════════════════════════

app = FastAPI(
    title="Hardware AI Procurement Agent",
    description="RAG API — Firecrawl · Sentence-Transformers · Ollama",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Serve frontend (static HTML) ─────────────────────────────────────────────

@app.get("/", tags=["frontend"], include_in_schema=False)
def serve_frontend():
    """Serve the main web UI."""
    return FileResponse(BASE_DIR / "static" / "index.html", media_type="text/html")


# ══════════════════════════════════════════════════════════════════════════════
#  PYDANTIC v2 REQUEST / RESPONSE SCHEMAS
# ══════════════════════════════════════════════════════════════════════════════

class SearchRequest(BaseModel):
    topic: str = Field(..., example="NVIDIA GPU prices 2025")
    limit: int = Field(5, ge=1, le=20, description="Max pages to crawl")


class SearchResponse(BaseModel):
    topic:        str
    pages_found:  int
    chunks_added: int
    sources:      list[str]
    duration_ms:  int


class QueryRequest(BaseModel):
    question: str = Field(..., example="What is the best GPU for deep learning?")
    top_k:    int = Field(5, ge=1, le=20)


class QueryResponse(BaseModel):
    question:    str
    answer:      str
    sources:     list[str]
    chunks:      list[dict]
    duration_ms: int


class SearchAndAskRequest(BaseModel):
    # ── MEMORY: topic is now optional — reuses last searched topic for follow-ups
    topic:    Optional[str] = Field(None, example="NVIDIA H100 procurement pricing")
    question: str = Field(..., example="How much does the H100 cost and where to buy?")
    limit:    int = Field(5, ge=1, le=20)
    top_k:    int = Field(5, ge=1, le=20)


class SearchAndAskResponse(BaseModel):
    topic:         str
    question:      str
    answer:        str
    pages_indexed: int
    chunks_added:  int
    sources:       list[str]
    chunks:        list[dict]
    duration_ms:   int
    memory_messages: int          # ← MEMORY: how many messages in history


# ══════════════════════════════════════════════════════════════════════════════
#  ENDPOINTS
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/health", tags=["system"])
def health():
    """Quick liveness check."""
    return {"status": "ok", "model": OLLAMA_MODEL, "embed": EMBED_MODEL}


@app.get("/info", tags=["system"])
def info():
    """Vector store statistics."""
    return state.vector_store.stats


@app.delete("/reset", tags=["system"])
def reset():
    """Clear the entire knowledge base."""
    state.vector_store.reset()
    return {"status": "reset", "message": "Knowledge base cleared."}


@app.post("/search", response_model=SearchResponse, tags=["knowledge"])
def search(req: SearchRequest):
    """Crawl the web on a topic and store results in the vector knowledge base."""
    if state.searcher is None:
        raise HTTPException(
            status_code=503,
            detail="WebSearcher disabled — set FIRECRAWL_API_KEY env var.",
        )

    t0   = time.time()
    docs = state.searcher.search(req.topic, req.limit)
    if not docs:
        raise HTTPException(status_code=404, detail="No content found for this topic.")

    added = state.vector_store.add(docs)
    ms    = int((time.time() - t0) * 1000)

    return SearchResponse(
        topic=req.topic,
        pages_found=len(docs),
        chunks_added=added,
        sources=[d["source"] for d in docs],
        duration_ms=ms,
    )


@app.post("/query", response_model=QueryResponse, tags=["agent"])
def query(req: QueryRequest):
    """Query the knowledge base and get an AI-generated answer.
    The knowledge base must have content (use /search first)."""
    if state.vector_store.stats["num_chunks"] == 0:
        raise HTTPException(
            status_code=400,
            detail="Knowledge base is empty. Call POST /search first.",
        )

    t0     = time.time()
    chunks = state.vector_store.query(req.question, req.top_k)
    # ── MEMORY: pass conversation history to LLM ──────────────────────────────
    answer = state.llm.generate(req.question, chunks, history=state.memory.history)
    ms     = int((time.time() - t0) * 1000)

    # ── MEMORY: save this Q&A pair ────────────────────────────────────────────
    state.memory.add(req.question, answer)

    return QueryResponse(
        question=req.question,
        answer=answer,
        sources=list({c["source"] for c in chunks}),
        chunks=chunks,
        duration_ms=ms,
    )


@app.post("/search-and-ask", response_model=SearchAndAskResponse, tags=["agent"])
def search_and_ask(req: SearchAndAskRequest):
    """One-shot endpoint: search the web → index → answer your question.
    No prior /search call needed. Topic is optional for follow-up questions."""
    if state.searcher is None:
        raise HTTPException(
            status_code=503,
            detail="WebSearcher disabled — set FIRECRAWL_API_KEY env var.",
        )

    # ── MEMORY: if no topic provided, reuse the last searched topic ───────────
    topic = req.topic or state.memory.last_topic
    if not topic:
        raise HTTPException(
            status_code=400,
            detail="No topic provided and no previous topic in memory.",
        )

    t0 = time.time()

    # 1. Search & index
    docs = state.searcher.search(topic, req.limit)
    if not docs:
        raise HTTPException(status_code=404, detail="No content found for this topic.")
    added = state.vector_store.add(docs)

    # ── MEMORY: remember this topic for follow-ups ────────────────────────────
    state.memory.last_topic = topic

    # 2. Retrieve + generate (with conversation history)
    chunks = state.vector_store.query(req.question, req.top_k)
    answer = state.llm.generate(req.question, chunks, history=state.memory.history)
    ms     = int((time.time() - t0) * 1000)

    # ── MEMORY: save this Q&A pair ────────────────────────────────────────────
    state.memory.add(req.question, answer)

    return SearchAndAskResponse(
        topic=topic,
        question=req.question,
        answer=answer,
        pages_indexed=len(docs),
        chunks_added=added,
        sources=list({c["source"] for c in chunks}),
        chunks=chunks,
        duration_ms=ms,
        memory_messages=state.memory.count,
    )


# ══════════════════════════════════════════════════════════════════════════════
#  MEMORY ENDPOINTS
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/history", tags=["memory"])
def get_history():
    """Return full conversation history."""
    return {
        "messages":      state.memory.history,
        "count":         state.memory.count,
        "max_pairs":     MAX_MEMORY_PAIRS,
        "last_topic":    state.memory.last_topic,
    }


@app.delete("/clear-history", tags=["memory"])
def clear_history():
    """Wipe conversation memory (does NOT clear knowledge base)."""
    state.memory.clear()
    return {"status": "cleared", "message": "Conversation memory cleared."}


# ── Run directly ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api_server:app", host="0.0.0.0", port=8000, reload=True)
