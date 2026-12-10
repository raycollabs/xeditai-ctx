import math
import re
from typing import Protocol, Sequence


class DimensionMismatch(ValueError):
    pass


class NotFound(KeyError):
    pass


class VectorPort(Protocol):
    def upsert(self, collection: str, items: Sequence[tuple], key: str) -> int:
        ...

    def search(
        self,
        collection: str,
        query_vector: Sequence[float],
        k: int,
        allowed_ids: Sequence[str] | None = None,
    ) -> list[tuple]:
        ...

    def drop(self, collection: str, key: str) -> None:
        ...


def _tokenize(text: str) -> list[str]:
    return re.findall(r'[a-z0-9_]+', text.lower())


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (norm_a * norm_b)


class MemoryVectorStore:
    def __init__(self) -> None:
        # Sample: Create a store with no collections and no applied keys.
        self.collections: dict[str, dict] = {}
        self.keys: dict[str, int] = {}

    def upsert(self, collection: str, items: Sequence[tuple], key: str) -> int:
        # Sample: Upsert 2 items with key V-1. Return 2. Upsert again with V-1. Return 2 with no change.
        if key in self.keys:
            return self.keys[key]
        held = self.collections.setdefault(collection, {'size': None, 'items': {}})
        size = held['size']
        for _, _, vector in items:
            if size is None:
                size = len(vector)
            if len(vector) != size:
                raise DimensionMismatch(f'Expected {size}, got {len(vector)}')
        held['size'] = size
        for item_id, text, vector in items:
            held['items'][item_id] = (text, list(vector))
        self.keys[key] = len(items)
        return len(items)

    def search(
        self,
        collection: str,
        query_vector: Sequence[float],
        k: int,
        allowed_ids: Sequence[str] | None = None,
    ) -> list[tuple[str, float]]:
        # Sample: Search collection C-1 with vector (1, 0) and k 2. Return 2 tuples sorted by descending score then id.
        held = self.collections.get(collection)
        if held is None:
            raise NotFound(collection)
        if held['size'] is not None and len(query_vector) != held['size']:
            raise DimensionMismatch(f'Expected {held["size"]}, got {len(query_vector)}')
        allowed = set(allowed_ids) if allowed_ids is not None else None
        scored = []
        for item_id, (_, vector) in held['items'].items():
            if allowed is not None and item_id not in allowed:
                continue
            scored.append((item_id, round(_cosine(query_vector, vector), 6)))
        return sorted(scored, key=lambda pair: (-pair[1], pair[0]))[:k]

    def hybrid_search(
        self,
        collection: str,
        query_text: str,
        query_vector: Sequence[float] | None = None,
        k: int = 5,
        allowed_ids: Sequence[str] | None = None,
        alpha: float = 0.5,
    ) -> list[dict]:
        # Sample: Search collection C-1 with text "settlement lock" and vector (1, 0). Return top k dicts with id and score.
        held = self.collections.get(collection)
        if held is None:
            raise NotFound(collection)
        if query_vector is not None and held['size'] is not None and len(query_vector) != held['size']:
            raise DimensionMismatch(f'Expected {held["size"]}, got {len(query_vector)}')
        allowed = set(allowed_ids) if allowed_ids is not None else None
        docs = [
            (item_id, text, vector, _tokenize(text))
            for item_id, (text, vector) in held['items'].items()
            if allowed is None or item_id in allowed
        ]
        if not docs or k <= 0:
            return []

        bm25_scores = self._bm25(query_text, docs)
        max_bm25 = max(bm25_scores.values(), default=0.0)
        results = []
        for item_id, text, vector, _ in docs:
            kw_raw = bm25_scores.get(item_id, 0.0)
            kw_norm = (kw_raw / max_bm25) if max_bm25 > 0.0 else 0.0
            if query_vector is not None:
                vec_raw = _cosine(query_vector, vector)
                vec_norm = max(0.0, (vec_raw + 1.0) / 2.0)
                score = alpha * vec_norm + (1.0 - alpha) * kw_norm
            else:
                vec_raw = 0.0
                score = kw_norm
            results.append(
                {
                    'id': item_id,
                    'score': round(score, 6),
                    'vectorScore': round(vec_raw, 6),
                    'keywordScore': round(kw_raw, 6),
                    'text': text,
                }
            )
        results.sort(key=lambda item: (-item['score'], item['id']))
        return results[:k]

    def _bm25(self, query_text: str, docs: list[tuple[str, str, list[float], list[str]]]) -> dict[str, float]:
        query_terms = list(dict.fromkeys(_tokenize(query_text)))
        if not query_terms:
            return {}
        n_docs = len(docs)
        avg_dl = sum(len(tokens) for _, _, _, tokens in docs) / n_docs or 1.0
        k1 = 1.5
        b = 0.75
        df: dict[str, int] = {}
        for _, _, _, tokens in docs:
            for term in set(tokens):
                df[term] = df.get(term, 0) + 1

        scores: dict[str, float] = {}
        for item_id, _, _, tokens in docs:
            dl = len(tokens)
            tf_map: dict[str, int] = {}
            for token in tokens:
                tf_map[token] = tf_map.get(token, 0) + 1
            total = 0.0
            for term in query_terms:
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                term_df = df.get(term, 0)
                idf = math.log(1.0 + (n_docs - term_df + 0.5) / (term_df + 0.5))
                denom = tf + k1 * (1.0 - b + b * (dl / avg_dl))
                total += idf * (tf * (k1 + 1.0)) / denom
            scores[item_id] = total
        return scores

    def drop(self, collection: str, key: str) -> None:
        # Sample: Drop collection C-1 with key V-9. Search C-1. Raise NotFound.
        if key in self.keys:
            return
        self.collections.pop(collection, None)
        self.keys[key] = 0
