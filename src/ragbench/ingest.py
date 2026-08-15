"""Ingest pipeline: loader -> chunker -> embedder -> SQLite (dense) + BM25 (sparse)."""

from __future__ import annotations

from pathlib import Path

from ragbench.chunker import chunk_text
from ragbench.embed import DEFAULT_MODEL, embed_texts
from ragbench.loaders import iter_documents
from ragbench.sparse import BM25Index
from ragbench.storage import Index, IndexMeta

# Documents are embedded in batches so ingest streams rather than holding an
# entire large corpus's chunks (and their embeddings) in memory at once.
BATCH_SIZE = 64


def ingest(
    path: str | Path,
    out: str | Path,
    chunk_size: int = 200,
    overlap: int = 40,
    model: str = DEFAULT_MODEL,
) -> Index:
    """Ingest every supported document under `path` into a fresh index at `out`.

    Returns the built Index. Safe to call on an empty/near-empty corpus:
    zero-chunk documents are simply skipped, not treated as an error.
    """
    index = Index(out)
    index.init()

    all_chunk_ids: list[int] = []
    all_texts: list[str] = []
    embedding_dim = 0

    with index.connect() as conn:
        pending_texts: list[str] = []
        pending_refs: list[tuple[int, int, int]] = []  # (document_id, position) placeholders resolved below

        def flush_batch():
            nonlocal embedding_dim
            if not pending_texts:
                return
            vectors = embed_texts(pending_texts, model_name=model)
            if vectors.size and embedding_dim == 0:
                embedding_dim = vectors.shape[1]
            for (document_id, token_count, position), text, vec in zip(
                pending_refs, pending_texts, vectors
            ):
                chunk_id = index.add_chunk(
                    conn,
                    document_id=document_id,
                    text=text,
                    token_count=token_count,
                    position=position,
                    embedding=vec,
                    model_name=model,
                )
                all_chunk_ids.append(chunk_id)
                all_texts.append(text)
            pending_texts.clear()
            pending_refs.clear()

        for doc in iter_documents(path):
            document_id = index.add_document(conn, doc.source_path, doc.raw_text, metadata={})
            for chunk in chunk_text(doc.raw_text, chunk_size=chunk_size, overlap=overlap):
                pending_texts.append(chunk.text)
                pending_refs.append((document_id, chunk.token_count, chunk.position))
                if len(pending_texts) >= BATCH_SIZE:
                    flush_batch()
        flush_batch()
        conn.commit()

    bm25 = BM25Index.build(all_chunk_ids, all_texts)
    bm25.save(index.index_dir / "bm25.pkl")

    index.write_meta(
        IndexMeta(
            model_name=model,
            chunk_size=chunk_size,
            overlap=overlap,
            embedding_dim=embedding_dim,
        )
    )
    return index
