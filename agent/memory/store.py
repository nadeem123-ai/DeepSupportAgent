"""
Multi-layer memory system — all free, local storage.

Tier 1 — Working memory  : last N turns in RAM (scratchpad)
Tier 2 — Episodic memory : ChromaDB vector store (past conversations)
Tier 3 — Skill library   : static JSON knowledge base (product FAQs, SOPs)
"""
import json
import uuid
import time
from collections import deque
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions

from config.settings import get_settings

settings = get_settings()


# ── Tier 1: Working Memory ────────────────────────────────────────────────────

class WorkingMemory:
    """In-RAM sliding window of recent messages."""

    def __init__(self, max_size: int = None):
        self._size = max_size or settings.working_memory_size
        self._buf: deque[dict] = deque(maxlen=self._size)

    def add(self, role: str, content: str):
        self._buf.append({"role": role, "content": content, "ts": time.time()})

    def get_messages(self) -> list[dict]:
        return [{"role": m["role"], "content": m["content"]} for m in self._buf]

    def clear(self):
        self._buf.clear()

    def __len__(self):
        return len(self._buf)


# ── Tier 2: Episodic Memory (ChromaDB) ───────────────────────────────────────

class EpisodicMemory:
    """
    Persists conversation turns as embeddings in ChromaDB.
    Uses the built-in default embedding function (sentence-transformers,
    downloaded once automatically — no API key needed).
    """

    def __init__(self):
        self._client = chromadb.PersistentClient(
            path=settings.chroma_persist_dir
        )
        self._ef = embedding_functions.DefaultEmbeddingFunction()
        self._col = self._client.get_or_create_collection(
            name="episodic_memory",
            embedding_function=self._ef,
            metadata={"hnsw:space": "cosine"},
        )

    def store(self, session_id: str, role: str, content: str, metadata: dict = None):
        doc_id = str(uuid.uuid4())
        meta = {"session_id": session_id, "role": role, "ts": time.time()}
        if metadata:
            meta.update(metadata)
        self._col.add(documents=[content], metadatas=[meta], ids=[doc_id])

    def recall(self, query: str, session_id: str = None, n: int = 3) -> list[str]:
        """Semantic search — returns most relevant past interactions."""
        where = {"session_id": session_id} if session_id else None
        try:
            results = self._col.query(
                query_texts=[query],
                n_results=min(n, self._col.count() or 1),
                where=where,
            )
            return results["documents"][0] if results["documents"] else []
        except Exception:
            return []

    def count(self) -> int:
        return self._col.count()


# ── Tier 3: Skill Library (JSON knowledge base) ───────────────────────────────

class SkillLibrary:
    """
    Static knowledge base loaded from JSON files in data/knowledge_base/.
    Acts as the agent's long-term procedural memory (SOPs, FAQs, policies).
    """

    def __init__(self):
        self._kb_dir = Path("data/knowledge_base")
        self._kb_dir.mkdir(parents=True, exist_ok=True)
        self._skills: dict[str, dict] = {}
        self._load_all()

    def _load_all(self):
        for f in self._kb_dir.glob("*.json"):
            try:
                data = json.loads(f.read_text())
                self._skills[f.stem] = data
            except json.JSONDecodeError:
                pass

    def search(self, query: str) -> list[dict]:
        """Simple keyword search across all skill entries."""
        q = query.lower()
        hits = []
        for category, entries in self._skills.items():
            items = entries if isinstance(entries, list) else [entries]
            for item in items:
                text = json.dumps(item).lower()
                if any(word in text for word in q.split()):
                    hits.append({"category": category, **item})
        return hits[:5]

    def get_category(self, category: str) -> list[dict]:
        data = self._skills.get(category, [])
        return data if isinstance(data, list) else [data]

    def list_categories(self) -> list[str]:
        return list(self._skills.keys())


# ── Unified Memory Interface ───────────────────────────────────────────────────

class AgentMemory:
    """Single object passed through the agent graph."""

    def __init__(self):
        self.working = WorkingMemory()
        self.episodic = EpisodicMemory()
        self.skills = SkillLibrary()
