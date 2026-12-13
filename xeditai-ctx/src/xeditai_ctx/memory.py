import re
from collections.abc import Sequence
from typing import Any

from .sanitizer import CONSTRAINT_RE, MEMORY_NOTICE, redact_secrets, sanitize_tool_text
from .stores.memory import MemoryVectorStore
from .stores.postgres import PostgresContextStore
from .stores.sqlite import SqliteContextStore

_BUGFIX_RE = re.compile(r'\b(?:fixed|root cause|resolved|regression|workaround|patch)\b', re.IGNORECASE)
_DECISION_RE = re.compile(r'\b(?:decided|decision|use\s+\S+\s+instead|chosen|switch(?:ed)?\s+to)\b', re.IGNORECASE)


def _infer_kind_and_utility(text: str) -> tuple[str, float] | None:
    if CONSTRAINT_RE.search(text):
        return 'constraint', 1.5
    if _BUGFIX_RE.search(text):
        return 'bug_fix', 1.3
    if _DECISION_RE.search(text):
        return 'decision', 1.2
    return None


class CrossSessionMemory:
    def __init__(self, store: SqliteContextStore | PostgresContextStore) -> None:
        # Sample: Bind CrossSessionMemory to SqliteContextStore or PostgresContextStore for search and promotion.
        self.store = store

    def promote_from_turns(
        self,
        conversation_id: str,
        turns: Sequence[dict[str, Any]],
        *,
        topics: Sequence[str] = (),
        min_utility: float = 1.0,
    ) -> list[dict[str, Any]]:
        # Sample: Scan turns from C-1. Promote constraints, bug fixes, and decisions meeting min_utility.
        promoted: list[dict[str, Any]] = []
        tag_list = list(dict.fromkeys(str(t) for t in topics))
        for turn in turns:
            raw_text = str(turn.get('text', ''))
            cleaned = str(redact_secrets(sanitize_tool_text(raw_text)))
            if not cleaned.strip():
                continue
            inferred = _infer_kind_and_utility(cleaned)
            if inferred is None:
                continue
            kind, utility = inferred
            if utility < min_utility:
                continue
            refs = []
            if turn.get('path'):
                refs.append({'path': turn['path'], 'digest': turn.get('digest', '')})
            saved = self.store.insert_memory_item(
                {
                    'source_conversation': conversation_id,
                    'source_turns': [int(turn.get('turn_number', 0))],
                    'kind': kind,
                    'topic_tags': tag_list,
                    'content': cleaned[:600],
                    'refs': refs,
                    'utility_score': utility,
                    'authority_source': 'agent',
                }
            )
            promoted.append(saved)
        return promoted

    def search_memories(
        self,
        query: str,
        *,
        limit: int = 5,
        kind: str | None = None,
        exclude_conversation: str | None = None,
    ) -> list[dict[str, Any]]:
        # Sample: Search "pkce constraint" across all past conversations. Return top ranked memories with MEMORY_NOTICE.
        items = self.store.list_memory_items(
            status='active',
            kind=kind,
            exclude_conversation=exclude_conversation,
            limit=500,
        )
        if not items or limit <= 0:
            return []

        vec = MemoryVectorStore()
        by_id: dict[str, dict[str, Any]] = {}
        docs: list[tuple[str, str, list[float]]] = []
        for item in items:
            mid = str(item['memory_id'])
            by_id[mid] = item
            searchable = item['content'] + ' ' + ' '.join(item['topic_tags'])
            docs.append((mid, searchable, [0.0]))
        vec.upsert('memories', docs, key='search')
        hits = vec.hybrid_search('memories', query, k=min(len(docs), limit * 3))

        ranked: list[tuple[float, dict[str, Any]]] = []
        for hit in hits:
            if float(hit['score']) <= 0.0:
                continue
            item = by_id[hit['id']]
            combined = float(hit['score']) * (0.7 + 0.3 * min(2.0, float(item['utility_score'])))
            ranked.append((combined, item))
        ranked.sort(key=lambda pair: (-pair[0], -float(pair[1]['created_at'])))

        selected: list[dict[str, Any]] = []
        for score, item in ranked[:limit]:
            self.store.record_memory_recall(str(item['memory_id']))
            selected.append(
                {
                    **item,
                    'searchScore': round(score, 4),
                    'notice': MEMORY_NOTICE,
                }
            )
        return selected

    def supersede(self, old_memory_id: str, new_item: dict[str, Any]) -> dict[str, Any]:
        # Sample: Save new memory M-2 and supersede agent-authored M-1 while keeping human_locked records intact.
        created = self.store.insert_memory_item(new_item)
        self.store.supersede_memory_item(old_memory_id, str(created['memory_id']))
        return created
