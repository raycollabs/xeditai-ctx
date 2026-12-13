import re
from collections.abc import Sequence
from typing import Any

from .sanitizer import CONSTRAINT_RE, sanitize_tool_text
from .stores.memory import MemoryVectorStore
from .stores.postgres import PostgresContextStore
from .stores.sqlite import SqliteContextStore
from .trajectory import StagePrediction

_STOP_WORDS = frozenset({
    'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from', 'has', 'have',
    'if', 'in', 'is', 'it', 'of', 'on', 'or', 'that', 'the', 'this', 'to', 'was',
    'were', 'will', 'with',
})


def _content_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r'[a-z0-9_./-]+', text.lower())
        if len(tok) > 1 and tok not in _STOP_WORDS
    }


def _default_next_prompts(stage: str, paths: list[str], topic: str) -> list[str]:
    target = paths[0] if paths else topic
    if stage == 'design':
        return [
            f'Implement {target}',
            f'Write module code for {target}',
            f'Create schema and interfaces for {target}',
        ]
    if stage == 'coding':
        return [
            f'Run tests for {target}',
            f'Verify edge cases and type checks in {target}',
            f'Fix failing tests in {target}',
        ]
    if stage == 'testing':
        return [
            f'Fix failure in {target}',
            f'Deploy and publish {target}',
            f'Run full regression suite for {target}',
        ]
    return [
        f'Verify deployment and health checks for {target}',
        f'Monitor logs and rollback plan for {target}',
    ]


class ActionLedger:
    def __init__(self, store: SqliteContextStore | PostgresContextStore) -> None:
        # Sample: Bind ActionLedger to SqliteContextStore or PostgresContextStore.
        self.store = store

    def summarize_turn_window(
        self,
        turns: Sequence[dict[str, Any]],
        stage: StagePrediction,
    ) -> dict[str, Any]:
        # Sample: Summarize 3 coding turns touching src/auth.py. Return action_summary, predicted_next_prompts, and active_refs.
        cleaned_lines: list[str] = []
        paths: list[str] = []
        constraints: list[str] = []
        refs: list[dict[str, Any]] = []
        for turn in turns:
            text = sanitize_tool_text(str(turn.get('text', '')))
            if turn.get('path'):
                paths.append(str(turn['path']))
            for line in text.splitlines():
                stripped = line.strip()
                if stripped and CONSTRAINT_RE.search(stripped):
                    constraints.append(stripped[:200])
            excerpt = ' '.join(text.split())[:160]
            if excerpt:
                cleaned_lines.append(f"{turn.get('role', 'user')}: {excerpt}")
            refs.append(
                {
                    'turn_number': int(turn.get('turn_number', 0)),
                    'path': turn.get('path'),
                    'digest': turn.get('digest', ''),
                }
            )

        unique_paths = list(dict.fromkeys(paths))
        unique_constraints = list(dict.fromkeys(constraints))
        topic = stage.topics[0] if stage.topics else 'current task'
        summary_head = f"[{stage.current_stage}] " + (' | '.join(cleaned_lines[-3:]) if cleaned_lines else topic)
        return {
            'action_summary': summary_head[:600],
            'predicted_next_prompts': _default_next_prompts(stage.current_stage, unique_paths, topic),
            'active_refs': {
                'paths': unique_paths,
                'constraints': unique_constraints,
                'refs': refs,
            },
        }

    def record_action(
        self,
        conversation_id: str,
        action: dict[str, Any],
    ) -> dict[str, Any]:
        # Sample: Record summarized action for C-1 turns 1 to 3 with prewarmed_bundle. Return saved action dict.
        return self.store.insert_action_summary({'conversation_id': conversation_id, **action})

    def match_next_prompt(
        self,
        conversation_id: str,
        user_prompt: str,
        *,
        min_score: float = 0.25,
        limit: int = 8,
    ) -> dict[str, Any] | None:
        # Sample: Match incoming prompt "Run tests for src/auth.py" to cached action. Return action with matchScore.
        candidates = self.store.list_action_summaries(conversation_id, limit=limit)
        if not candidates:
            return None
        query_tokens = _content_tokens(user_prompt)
        if not query_tokens:
            return None

        vec_store = MemoryVectorStore()
        docs: list[tuple[str, str, list[float]]] = []
        by_id: dict[str, dict[str, Any]] = {}
        for item in candidates:
            aid = str(item['action_id'])
            by_id[aid] = item
            joined = item['action_summary'] + ' ' + ' '.join(item['predicted_next_prompts'])
            docs.append((aid, joined, [0.0]))
        vec_store.upsert('actions', docs, key='match')
        hits = vec_store.hybrid_search('actions', user_prompt, k=min(3, len(docs)))

        best_action: dict[str, Any] | None = None
        best_score = 0.0
        for hit in hits:
            item = by_id[hit['id']]
            prompt_overlap = max(
                (
                    len(query_tokens & _content_tokens(cand)) / max(1, len(query_tokens | _content_tokens(cand)))
                    for cand in item['predicted_next_prompts']
                ),
                default=0.0,
            )
            summary_tokens = _content_tokens(item['action_summary'])
            summary_overlap = len(query_tokens & summary_tokens) / max(1, len(query_tokens))
            combined = max(prompt_overlap, 0.5 * summary_overlap + 0.5 * float(hit['score']))
            if combined > best_score:
                best_score = combined
                best_action = item

        if best_action is None or best_score < min_score:
            return None
        self.store.increment_action_match(str(best_action['action_id']))
        return {**best_action, 'matchScore': round(best_score, 4)}
