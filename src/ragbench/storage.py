"""SQLite-backed storage for documents, chunks, and chunk embeddings.

SQLite (not Postgres+pgvector) is the v1 storage engine: it needs no server,
which keeps `ragbench ingest` a true one-command, zero-config operation for
a folder of local files. Swapping in pgvector later only touches this
module's I/O — the retriever interfaces in `retrieve.py` are storage-agnostic.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_path TEXT NOT NULL,
    raw_text TEXT NOT NULL,
    metadata TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL REFERENCES documents(id),
    text TEXT NOT NULL,
    token_count INTEGER NOT NULL,
    position INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS chunk_embeddings (
    chunk_id INTEGER PRIMARY KEY REFERENCES chunks(id),
    embedding BLOB NOT NULL,
    dim INTEGER NOT NULL,
    model_name TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS eval_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    retriever_type TEXT NOT NULL,
    recall_at_5 REAL,
    recall_at_10 REAL,
    mrr REAL,
    precision_at_5 REAL,
    p50_latency_ms REAL,
    p95_latency_ms REAL,
    git_commit_sha TEXT
);
"""


@dataclass
class IndexMeta:
    model_name: str
    chunk_size: int
    overlap: int
    embedding_dim: int


class Index:
    """A ragbench index directory: index.db (SQLite) + meta.json."""

    def __init__(self, index_dir: str | Path):
        self.index_dir = Path(index_dir)
        self.db_path = self.index_dir / "index.db"
        self.meta_path = self.index_dir / "meta.json"

    def init(self) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.executescript(SCHEMA)

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def write_meta(self, meta: IndexMeta) -> None:
        self.meta_path.write_text(
            json.dumps(
                {
                    "model_name": meta.model_name,
                    "chunk_size": meta.chunk_size,
                    "overlap": meta.overlap,
                    "embedding_dim": meta.embedding_dim,
                }
            ),
            encoding="utf-8",
        )

    def read_meta(self) -> IndexMeta:
        data = json.loads(self.meta_path.read_text(encoding="utf-8"))
        return IndexMeta(**data)

    def add_document(self, conn: sqlite3.Connection, source_path: str, raw_text: str, metadata: dict) -> int:
        cur = conn.execute(
            "INSERT INTO documents (source_path, raw_text, metadata) VALUES (?, ?, ?)",
            (source_path, raw_text, json.dumps(metadata)),
        )
        return cur.lastrowid

    def add_chunk(
        self,
        conn: sqlite3.Connection,
        document_id: int,
        text: str,
        token_count: int,
        position: int,
        embedding: np.ndarray,
        model_name: str,
    ) -> int:
        cur = conn.execute(
            "INSERT INTO chunks (document_id, text, token_count, position) VALUES (?, ?, ?, ?)",
            (document_id, text, token_count, position),
        )
        chunk_id = cur.lastrowid
        vec = np.asarray(embedding, dtype=np.float32)
        conn.execute(
            "INSERT INTO chunk_embeddings (chunk_id, embedding, dim, model_name) VALUES (?, ?, ?, ?)",
            (chunk_id, vec.tobytes(), vec.shape[0], model_name),
        )
        return chunk_id

    def all_chunks(self, conn: sqlite3.Connection) -> list[sqlite3.Row]:
        return conn.execute("SELECT id, document_id, text, token_count, position FROM chunks ORDER BY id").fetchall()

    def all_embeddings(self, conn: sqlite3.Connection) -> tuple[list[int], np.ndarray]:
        rows = conn.execute(
            "SELECT chunk_id, embedding, dim FROM chunk_embeddings ORDER BY chunk_id"
        ).fetchall()
        if not rows:
            return [], np.zeros((0, 0), dtype=np.float32)
        dim = rows[0]["dim"]
        ids = [r["chunk_id"] for r in rows]
        mat = np.zeros((len(rows), dim), dtype=np.float32)
        for i, r in enumerate(rows):
            mat[i] = np.frombuffer(r["embedding"], dtype=np.float32)
        return ids, mat

    def chunk_count(self, conn: sqlite3.Connection) -> int:
        return conn.execute("SELECT COUNT(*) AS c FROM chunks").fetchone()["c"]
