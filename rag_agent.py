#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════╗
║     Hardware AI Procurement Agent — Interactive CLI           ║
║     Firecrawl + Sentence-Transformers + Ollama               ║
╚══════════════════════════════════════════════════════════════╝

Same RAG pipeline as the API server, but as a terminal chat.

Commands:
  /search <topic>    — crawl the web and index content
  /info              — show knowledge base stats
  /reset             — clear the knowledge base
  /help              — show available commands
  /quit              — exit

Anything else is treated as a question against the knowledge base.

Run:
  python rag_agent.py

Requires:
  ollama serve       (in a separate terminal)
  pip install -r requirements.txt
"""

import os
import re
import sys
import time
import logging
import numpy as np
from typing import Optional
from dataclasses import dataclass, field

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.prompt import Prompt
from rich import box

# ── Optional: load .env file ─────────────────────────────────────────────────
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
)
log = logging.getLogger("rag-cli")

console = Console()

# ── Config from environment ──────────────────────────────────────────────────
FIRECRAWL_API_KEY = os.getenv("FIRECRAWL_API_KEY", "")
OLLAMA_MODEL      = os.getenv("OLLAMA_MODEL", "llama3.2")
EMBED_MODEL       = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")
CHUNK_SIZE        = int(os.getenv("CHUNK_SIZE", "250"))
CHUNK_OVERLAP     = int(os.getenv("CHUNK_OVERLAP", "40"))
TOP_K             = int(os.getenv("TOP_K", "5"))
SEARCH_LIMIT      = int(os.getenv("SEARCH_LIMIT", "5"))


# ══════════════════════════════════════════════════════════════════════════════
#  VECTOR STORE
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
        self.model   = SentenceTransformer(EMBED_MODEL)
        self.chunks: list[Chunk] = []
        self.matrix: Optional[np.ndarray] = None
        self.sources: set[str] = set()

    @staticmethod
    def _chunk(text: str, source: str, title: str) -> list[Chunk]:
        words = text.split()
        step  = max(1, CHUNK_SIZE - CHUNK_OVERLAP)
        chunks = []
        for i in range(0, len(words), step):
            segment = " ".join(words[i : i + CHUNK_SIZE])
            if len(segment.strip()) > 60:
                chunks.append(Chunk(text=segment, source=source, title=title))
        return chunks

    def add(self, docs: list[dict]) -> int:
        new_chunks: list[Chunk] = []
        for doc in docs:
            if doc["source"] in self.sources:
                continue
            new_chunks.extend(
                self._chunk(doc["text"], doc["source"], doc.get("title", ""))
            )
            self.sources.add(doc["source"])

        if not new_chunks:
            return 0

        vectors = self.model.encode(
            [c.text for c in new_chunks],
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=32,
        )
        for chunk, vec in zip(new_chunks, vectors):
            chunk.vector = vec

        self.chunks.extend(new_chunks)
        self.matrix = np.array(
            [c.vector for c in self.chunks], dtype=np.float32
        )
        return len(new_chunks)

    def query(self, q: str, top_k: int = TOP_K) -> list[dict]:
        if self.matrix is None:
            return []
        q_vec  = self.model.encode([q], normalize_embeddings=True)[0]
        scores = self.matrix @ q_vec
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

    def reset(self):
        self.chunks.clear()
        self.sources.clear()
        self.matrix = None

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
    def __init__(self):
        if not FIRECRAWL_API_KEY:
            raise RuntimeError("FIRECRAWL_API_KEY env var is not set")
        from firecrawl import FirecrawlApp
        from firecrawl.v2.types import ScrapeOptions
        self._ScrapeOptions = ScrapeOptions
        self.app = FirecrawlApp(api_key=FIRECRAWL_API_KEY)

    def search(self, query: str, limit: int = SEARCH_LIMIT) -> list[dict]:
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
            raise RuntimeError(f"Firecrawl error: {e}")

        docs = []
        for r in (results.web or []):
            url   = getattr(r, "url",         "")
            title = getattr(r, "title",       "") or ""
            md    = getattr(r, "markdown",    None)
            desc  = getattr(r, "description", "") or ""
            text  = self._clean(md or desc)
            if text and len(text.split()) > 30:
                docs.append({"text": text, "source": url, "title": title})
        return docs

    @staticmethod
    def _clean(text: str) -> str:
        text = re.sub(r"!\[.*?\]\(.*?\)",      "",     text)
        text = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", text)
        text = re.sub(r"#{1,6}\s+",            "",     text)
        text = re.sub(r"`{1,3}[^`]*`{1,3}",   "",     text)
        text = re.sub(r"\n{3,}",               "\n\n", text)
        return text.strip()


# ══════════════════════════════════════════════════════════════════════════════
#  OLLAMA LLM
# ══════════════════════════════════════════════════════════════════════════════

class OllamaLLM:
    def __init__(self):
        import ollama as _ol
        self._ol   = _ol
        self.model = OLLAMA_MODEL

        try:
            available = [m.model for m in _ol.list().models]
            found = any(m.startswith(self.model) for m in available)
            if not found:
                console.print(
                    f"[bold red]⚠ Model '{self.model}' not found locally.[/]"
                )
                console.print(f"  Available models: {available}")
                console.print(
                    f"  Run: [bold]ollama pull {self.model}[/]"
                )
        except Exception as e:
            console.print(
                f"[bold red]⚠ Cannot reach Ollama[/]: {e}\n"
                f"  Make sure 'ollama serve' is running in another terminal."
            )

    def generate(self, query: str, chunks: list[dict]) -> str:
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

        try:
            resp = self._ol.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user",   "content": user},
                ],
            )
            return resp.message.content.strip()
        except Exception as e:
            raise RuntimeError(f"Ollama error: {e}")


# ══════════════════════════════════════════════════════════════════════════════
#  CLI APPLICATION
# ══════════════════════════════════════════════════════════════════════════════

def print_banner():
    """Print the startup banner."""
    banner = Text()
    banner.append("╔══════════════════════════════════════════════════════════╗\n", style="bold cyan")
    banner.append("║  ", style="bold cyan")
    banner.append("🔩 Hardware AI Procurement Agent", style="bold white")
    banner.append("                    ║\n", style="bold cyan")
    banner.append("║  ", style="bold cyan")
    banner.append("Interactive CLI — RAG Pipeline", style="dim")
    banner.append("                     ║\n", style="bold cyan")
    banner.append("╚══════════════════════════════════════════════════════════╝", style="bold cyan")
    console.print(banner)
    console.print()


def print_help():
    """Show available commands."""
    table = Table(
        title="Available Commands",
        box=box.ROUNDED,
        title_style="bold cyan",
        header_style="bold",
        show_lines=True,
    )
    table.add_column("Command", style="bold green", min_width=22)
    table.add_column("Description", style="white")
    table.add_row("/search <topic>", "Crawl the web on a topic and index results")
    table.add_row("/info",           "Show knowledge base statistics")
    table.add_row("/reset",          "Clear the entire knowledge base")
    table.add_row("/help",           "Show this help table")
    table.add_row("/quit",           "Exit the agent")
    table.add_row("<any text>",      "Ask a question (searches & answers in one shot)")
    console.print(table)
    console.print()


def show_info(vs: VectorStore):
    """Display knowledge base stats as a rich table."""
    s = vs.stats
    table = Table(
        title="📊 Knowledge Base Stats",
        box=box.ROUNDED,
        title_style="bold cyan",
        header_style="bold",
    )
    table.add_column("Metric", style="bold white", min_width=16)
    table.add_column("Value",  style="cyan")
    table.add_row("Chunks stored",  str(s["num_chunks"]))
    table.add_row("Sources indexed", str(s["num_sources"]))
    table.add_row("Embed model",    s["embed_model"])
    console.print(table)

    if s["sources"]:
        console.print()
        src_table = Table(
            title="📄 Indexed Sources",
            box=box.SIMPLE,
            title_style="bold",
        )
        src_table.add_column("#", style="dim", width=4)
        src_table.add_column("URL", style="cyan")
        for i, url in enumerate(s["sources"], 1):
            src_table.add_row(str(i), url)
        console.print(src_table)
    console.print()


def show_search_results(docs: list[dict], chunks_added: int, duration_ms: int):
    """Display indexed pages as a rich table after a search."""
    table = Table(
        title=f"🌐 Search Results — {len(docs)} pages → {chunks_added} chunks  ({duration_ms}ms)",
        box=box.ROUNDED,
        title_style="bold green",
        header_style="bold",
        show_lines=True,
    )
    table.add_column("#", style="dim", width=4)
    table.add_column("Title", style="bold white", max_width=40, overflow="ellipsis")
    table.add_column("URL", style="cyan", max_width=50, overflow="ellipsis")
    for i, doc in enumerate(docs, 1):
        table.add_row(str(i), doc.get("title", "—"), doc["source"])
    console.print(table)
    console.print()


def show_chunks(chunks: list[dict]):
    """Display retrieved chunk scores before the answer."""
    table = Table(
        title="🎯 Retrieved Context Chunks",
        box=box.SIMPLE_HEAVY,
        title_style="bold yellow",
        header_style="bold",
    )
    table.add_column("#",     style="dim", width=4)
    table.add_column("Score", style="bold green", width=8)
    table.add_column("Source", style="cyan", max_width=45, overflow="ellipsis")
    table.add_column("Preview", style="white", max_width=60, overflow="ellipsis")
    for i, c in enumerate(chunks, 1):
        preview = c["text"][:120].replace("\n", " ") + "…"
        table.add_row(str(i), f"{c['score']:.4f}", c["source"], preview)
    console.print(table)
    console.print()


def handle_search(topic: str, searcher: WebSearcher, vs: VectorStore):
    """Execute /search command."""
    if not topic:
        console.print("[yellow]Usage: /search <topic>[/]")
        return

    with console.status(f"[bold cyan]🌐 Searching the web for: {topic}[/]"):
        t0   = time.time()
        docs = searcher.search(topic, SEARCH_LIMIT)
        if not docs:
            console.print("[red]No content found for this topic.[/]")
            return
        added = vs.add(docs)
        ms    = int((time.time() - t0) * 1000)

    show_search_results(docs, added, ms)


def handle_query(question: str, vs: VectorStore, llm: OllamaLLM, searcher: Optional[WebSearcher]):
    """Handle a plain-text question (search + answer in one shot if KB is empty)."""

    # If knowledge base is empty, do a combined search+answer
    if vs.stats["num_chunks"] == 0:
        if searcher is None:
            console.print(
                "[red]Knowledge base is empty and WebSearcher is disabled.[/]\n"
                "Set FIRECRAWL_API_KEY in your .env file, then use /search first."
            )
            return

        console.print("[dim]Knowledge base is empty — searching the web first…[/]")
        with console.status(f"[bold cyan]🌐 Searching: {question}[/]"):
            t0   = time.time()
            docs = searcher.search(question, SEARCH_LIMIT)
            if not docs:
                console.print("[red]No content found. Try a different question.[/]")
                return
            added = vs.add(docs)
            search_ms = int((time.time() - t0) * 1000)
        show_search_results(docs, added, search_ms)

    # Retrieve & generate
    with console.status("[bold cyan]🤖 Retrieving context and generating answer…[/]"):
        t0     = time.time()
        chunks = vs.query(question, TOP_K)
        answer = llm.generate(question, chunks)
        gen_ms = int((time.time() - t0) * 1000)

    # Show chunk scores
    show_chunks(chunks)

    # Render answer as rich Markdown
    console.print(
        Panel(
            Markdown(answer),
            title="💡 Answer",
            title_align="left",
            border_style="bright_cyan",
            padding=(1, 2),
        )
    )

    # Sources footer
    sources = list({c["source"] for c in chunks})
    if sources:
        src_text = "\n".join(f"  • {s}" for s in sources)
        console.print(f"\n[bold]🔗 Sources:[/]\n[cyan]{src_text}[/]")

    console.print(f"[dim]⏱ Generation: {gen_ms}ms[/]\n")


def main():
    """Main interactive loop."""
    print_banner()

    # ── Initialize components ─────────────────────────────────────────────
    with console.status("[bold cyan]Loading embedding model…[/]"):
        vs = VectorStore()
    console.print(f"[green]✓[/] Embedding model loaded: [bold]{EMBED_MODEL}[/]")

    searcher: Optional[WebSearcher] = None
    try:
        searcher = WebSearcher()
        console.print("[green]✓[/] Firecrawl client ready")
    except RuntimeError as e:
        console.print(f"[yellow]⚠ WebSearcher disabled:[/] {e}")

    llm = OllamaLLM()
    console.print(f"[green]✓[/] Ollama model: [bold]{OLLAMA_MODEL}[/]")
    console.print()

    print_help()

    # ── REPL ──────────────────────────────────────────────────────────────
    while True:
        try:
            user_input = Prompt.ask("[bold bright_cyan]You[/]").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye![/]")
            break

        if not user_input:
            continue

        # ── Commands ──────────────────────────────────────────────────────
        if user_input.lower() in ("/quit", "/exit", "/q"):
            console.print("[dim]Goodbye![/]")
            break

        elif user_input.lower() == "/help":
            print_help()

        elif user_input.lower() == "/info":
            show_info(vs)

        elif user_input.lower() == "/reset":
            vs.reset()
            console.print("[green]✓ Knowledge base cleared.[/]\n")

        elif user_input.lower().startswith("/search"):
            topic = user_input[7:].strip()
            if searcher is None:
                console.print(
                    "[red]WebSearcher is disabled.[/] "
                    "Set FIRECRAWL_API_KEY in your .env file."
                )
            else:
                try:
                    handle_search(topic, searcher, vs)
                except Exception as e:
                    console.print(f"[red]Search error:[/] {e}")

        else:
            # Treat as a question
            try:
                handle_query(user_input, vs, llm, searcher)
            except Exception as e:
                console.print(f"[red]Error:[/] {e}")


if __name__ == "__main__":
    main()
