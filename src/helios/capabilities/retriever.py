"""Find the capabilities that fit a request: BM25, with embeddings on top if there are any."""

import logging
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from math import log, sqrt
from typing import Protocol

_LOG = logging.getLogger(__name__)
_WORD = re.compile(r"[^\W_]+")
_K1, _B = 1.5, 0.75
_RRF = 60
_STOP = frozenset(
    "a an and are as at be by can do for from has have how i in is it its me my of on or our that "
    "the their them this to use used using was we what when which will with you your not".split()
)


class Embedder(Protocol):
    async def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


def words(text: str) -> list[str]:
    """Split text into lower-case words without their most common English endings."""
    split = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)
    found = []
    for word in _WORD.findall(split.lower()):
        if word in _STOP:
            continue
        for ending in ("ing", "ies", "es", "ed", "s"):
            if word.endswith(ending) and len(word) - len(ending) >= 3:
                word = word.removesuffix(ending) + ("y" if ending == "ies" else "")
                break
        found.append(word.removesuffix("e") if len(word) > 4 else word)
    return found


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    size = sqrt(sum(x * x for x in a)) * sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b, strict=True)) / size if size else 0.0


class Retriever:
    """An index over a fixed set of named texts."""

    def __init__(self, documents: Mapping[str, str], embedder: Embedder | None = None) -> None:
        self._texts = dict(documents)
        self._embedder = embedder
        self._vectors: dict[str, list[float]] | None = None
        self._terms = {name: Counter(words(text)) for name, text in documents.items()}
        self._lengths = {name: sum(terms.values()) for name, terms in self._terms.items()}
        self._average = sum(self._lengths.values()) / max(1, len(self._lengths)) or 1.0
        self._frequency = Counter(term for terms in self._terms.values() for term in terms)

    def _bm25(self, query: str) -> list[str]:
        scores = {}
        total = len(self._terms)
        for name, terms in self._terms.items():
            norm = _K1 * (1 - _B + _B * self._lengths[name] / self._average)
            score = sum(
                log(1 + (total - self._frequency[term] + 0.5) / (self._frequency[term] + 0.5))
                * terms[term]
                * (_K1 + 1)
                / (terms[term] + norm)
                for term in set(words(query))
                if term in terms
            )
            if score > 0:
                scores[name] = score
        return sorted(scores, key=lambda name: -scores[name])

    async def _semantic(self, query: str) -> list[str]:
        if self._embedder is None:
            return []
        try:
            if self._vectors is None:
                vectors = await self._embedder.embed(list(self._texts.values()))
                self._vectors = dict(zip(self._texts, vectors, strict=True))
            (target,) = await self._embedder.embed([query])
            scores = {name: _cosine(target, vector) for name, vector in self._vectors.items()}
        except Exception as exc:
            # Keyword search still works, and a worse ranking is better than no run.
            _LOG.warning("embedding search failed: %s", type(exc).__name__)
            return []
        return sorted(scores, key=lambda name: -scores[name])

    async def rank(self, query: str) -> tuple[list[str], list[str]]:
        """Return every name, best first, and the names that share a word with the query."""
        matched = self._bm25(query)
        fused: Counter[str] = Counter()
        for ranking in (matched, await self._semantic(query)):
            for place, name in enumerate(ranking):
                fused[name] += 1 / (_RRF + place)  # type: ignore[assignment]
        ranked = sorted(self._texts, key=lambda name: -fused[name])
        keywords = set(matched)
        return ranked, [name for name in ranked if name in keywords]
