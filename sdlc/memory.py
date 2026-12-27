"""Memory & context management.
- ShortTermMemory: rolling window of recent agent messages (trimmed by char budget).
- LongTermMemory: persistent notes (team conventions, reviewer feedback) recalled semantically in later runs."""
import json
import os
import tempfile
import time
from collections import deque
from pathlib import Path

import numpy as np

from .rag.embeddings import Embedder


class ShortTermMemory:
    def __init__(self, max_items: int = 12, char_budget: int = 3000):
        self.items: deque = deque(maxlen=max_items)
        self.char_budget = char_budget

    def add(self, agent: str, content: str):
        self.items.append({"agent": agent, "content": content[:600]})

    def render(self) -> str:
        out, used = [], 0
        for it in reversed(self.items):  # newest first, stop at budget
            line = f"- {it['agent']}: {it['content']}"
            if used + len(line) > self.char_budget:
                break
            out.append(line)
            used += len(line)
        return "\n".join(reversed(out))


class LongTermMemory:
    def __init__(self, path: Path, embedder: Embedder, settings=None, rebuild=False):
        self.path, self.embedder, self.settings = Path(path), embedder, settings
        stored = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else []
        signature = stored.get("embedding") if isinstance(stored, dict) else None
        self.notes = stored.get("notes", []) if isinstance(stored, dict) else stored
        if self.notes:
            compatible = signature == embedder.signature
            if signature is None and not rebuild:
                expected = embedder.embed([note["text"] for note in self.notes])
                old = np.array([note["vec"] for note in self.notes])
                compatible = expected.shape == old.shape and np.allclose(expected, old, atol=1e-6)
            if rebuild:
                vectors = embedder.embed([note["text"] for note in self.notes])
                notes = [note | {"vec": vector.tolist()} for note, vector in zip(self.notes, vectors)]
                self._save(notes)
                self.notes = notes
            elif not compatible:
                raise ValueError("Embedding model/memory mismatch. Run 'python cli.py reindex' to rebuild memory vectors.")

    def _save(self, notes):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=self.path.parent, mode="w", encoding="utf-8", delete=False) as tmp:
            staged = Path(tmp.name)
            try:
                json.dump({"embedding": self.embedder.signature, "notes": notes}, tmp)
                tmp.flush()
                os.fsync(tmp.fileno())
            except BaseException:
                tmp.close()
                staged.unlink(missing_ok=True)
                raise
        try:
            os.replace(staged, self.path)
        except BaseException:
            staged.unlink(missing_ok=True)
            raise

    def remember(self, text, kind="feedback"):
        vec = self.embedder.embed([text])[0].tolist()
        notes = self.notes + [{"text": text, "kind": kind, "ts": time.time(), "vec": vec}]
        self._save(notes)
        self.notes = notes

    def recall(self, query, k=3):
        if not self.notes:
            return []
        q = self.embedder.embed([query])[0]
        scored = sorted(((float(np.dot(q, np.array(n["vec"]))), n["text"]) for n in self.notes), reverse=True)
        return [text for score, text in scored[:k] if score > 0]
