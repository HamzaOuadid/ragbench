"""Optional cross-encoder reranking stage.

Applied to the top-N of any retriever's output. If the cross-encoder model
can't be loaded (no network, download fails, etc.), reranking degrades
gracefully: the original ranking is returned unchanged with a clear warning,
rather than crashing the whole eval run.
"""

from __future__ import annotations

import sys

DEFAULT_RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_model_cache: dict[str, object] = {}
_reranker_instances: dict[str, "Reranker"] = {}
_warned = False


class Reranker:
    def __init__(self, model_name: str = DEFAULT_RERANK_MODEL):
        self.model_name = model_name
        self._model = None
        self._unavailable = False

    def _load(self):
        if self._model is not None or self._unavailable:
            return
        if self.model_name in _model_cache:
            self._model = _model_cache[self.model_name]
            return
        try:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
            _model_cache[self.model_name] = self._model
        except Exception as exc:  # noqa: BLE001 - any load failure degrades gracefully
            global _warned
            self._unavailable = True
            if not _warned:
                print(
                    f"[ragbench] WARNING: reranker model '{self.model_name}' unavailable "
                    f"({exc}); falling back to unreranked order.",
                    file=sys.stderr,
                )
                _warned = True

    def rerank(
        self,
        query: str,
        hits: list[tuple[int, float]],
        chunk_text_by_id: dict[int, str],
        top_k: int,
    ) -> list[tuple[int, float]]:
        if not hits:
            return []
        self._load()
        if self._unavailable:
            return hits[:top_k]

        pairs = [(query, chunk_text_by_id.get(chunk_id, "")) for chunk_id, _score in hits]
        scores = self._model.predict(pairs)
        reranked = sorted(zip((h[0] for h in hits), scores), key=lambda x: x[1], reverse=True)
        return [(chunk_id, float(score)) for chunk_id, score in reranked[:top_k]]


def rerank_hits(
    query: str,
    hits: list[tuple[int, float]],
    chunk_text_by_id: dict[int, str],
    top_k: int,
    model_name: str = DEFAULT_RERANK_MODEL,
) -> list[tuple[int, float]]:
    """Module-level convenience wrapper sharing one cached Reranker instance."""
    if model_name not in _reranker_instances:
        _reranker_instances[model_name] = Reranker(model_name)
    return _reranker_instances[model_name].rerank(query, hits, chunk_text_by_id, top_k)
