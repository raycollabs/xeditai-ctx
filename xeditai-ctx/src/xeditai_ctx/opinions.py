from collections.abc import Sequence
from typing import Any

from .sanitizer import OPINION_NOTICE
from .stores.memory import MemoryVectorStore
from .stores.postgres import PostgresContextStore
from .stores.sqlite import SqliteContextStore

DEFAULT_OPINIONS: tuple[dict[str, Any], ...] = (
    {
        'topic': 'concurrency',
        'applicable_stages': ['design', 'coding'],
        'title': 'Idempotent writes with lease fencing',
        'guidance': 'Guard background workers and state writes with monotonic generation/lease fences and idempotency keys.',
        'anti_patterns': 'Unfenced fire-and-forget writes or retrying non-idempotent mutations without a key.',
        'authority': 'advisory',
    },
    {
        'topic': 'database',
        'applicable_stages': ['design', 'coding'],
        'title': 'PostgreSQL SKIP LOCKED job claiming',
        'guidance': 'Use FOR UPDATE SKIP LOCKED with bounded lease_until timestamps for multi-worker Postgres queues.',
        'anti_patterns': 'Polling all pending rows without row locks or holding long transactions over model calls.',
        'authority': 'advisory',
    },
    {
        'topic': 'caching',
        'applicable_stages': ['design', 'coding'],
        'title': 'KV-cache prefix stability',
        'guidance': 'Keep system rules, pinned policies, and compacted session heads in an immutable prefix before volatile turns.',
        'anti_patterns': 'Injecting timestamps or unsorted tool hits at the top of the system prompt.',
        'authority': 'advisory',
    },
    {
        'topic': 'testing',
        'applicable_stages': ['testing'],
        'title': 'Isolated store fixtures and adversarial suites',
        'guidance': 'Run contract parity tests against isolated in-memory or temporary DBs, plus injection and secret-redaction checks.',
        'anti_patterns': 'Sharing mutable global test databases across test cases or asserting mocked shortcuts as full passes.',
        'authority': 'advisory',
    },
    {
        'topic': 'deployment',
        'applicable_stages': ['deployment'],
        'title': 'Forward-safe additive migrations',
        'guidance': 'Deploy additive schema migrations and feature-flagged workers before removing legacy columns or RPC fields.',
        'anti_patterns': 'Destructive column drops before draining in-flight workers.',
        'authority': 'advisory',
    },
)


class OpinionStore:
    def __init__(self, store: SqliteContextStore | PostgresContextStore, *, seed_defaults: bool = True) -> None:
        # Sample: Initialize OpinionStore with context store and seed default SDLC opinions.
        self.store = store
        if seed_defaults:
            self.seed_defaults()

    def seed_defaults(self) -> int:
        # Sample: Seed default generic architecture opinions idempotently. Return count seeded.
        for opinion in DEFAULT_OPINIONS:
            self.store.upsert_opinion(opinion)
        return len(DEFAULT_OPINIONS)

    def add_opinion(self, opinion: dict[str, Any]) -> dict[str, Any]:
        # Sample: Add pinned auth opinion for design and coding stages. Return stored opinion dict.
        return self.store.upsert_opinion(opinion)

    def retrieve_opinions(
        self,
        query: str,
        *,
        stage: str | None = None,
        topics: Sequence[str] = (),
        limit: int = 4,
    ) -> list[dict[str, Any]]:
        # Sample: Query "lease lock queue" for stage "coding". Return matching opinions framed with OPINION_NOTICE.
        all_opinions = self.store.list_opinions()
        filtered = [
            op for op in all_opinions
            if stage is None or stage in op['applicable_stages']
        ]
        if not filtered or limit <= 0:
            return []

        vec = MemoryVectorStore()
        by_id: dict[str, dict[str, Any]] = {}
        docs: list[tuple[str, str, list[float]]] = []
        for op in filtered:
            oid = str(op['opinion_id'])
            by_id[oid] = op
            text = f"{op['topic']} {op['title']} {op['guidance']}"
            docs.append((oid, text, [0.0]))
        vec.upsert('opinions', docs, key='opinions')
        hits = vec.hybrid_search('opinions', query, k=len(docs))

        topic_set = {t.lower() for t in topics}
        ranked: list[tuple[float, dict[str, Any]]] = []
        for hit in hits:
            op = by_id[hit['id']]
            score = float(hit['score'])
            if str(op['topic']).lower() in topic_set:
                score += 0.35
            if op['authority'] == 'pinned':
                score += 0.25
            if score > 0.0 or topic_set:
                ranked.append((score, op))
        ranked.sort(key=lambda pair: (-pair[0], pair[1]['title']))

        return [
            {
                **op,
                'matchScore': round(score, 4),
                'notice': OPINION_NOTICE,
            }
            for score, op in ranked[:limit]
        ]
