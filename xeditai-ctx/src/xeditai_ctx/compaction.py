import json
from collections.abc import Callable
from typing import Any

from .ports import SessionPort
from .sanitizer import CONSTRAINT_RE, SESSION_NOTICE

MERGE_FANOUT = 4
TREE_FIELDS = ('goal', 'decisions', 'corrections', 'openQuestions', 'nextAction', 'sourceTurns', 'refs')


def estimate_tokens(text: str) -> int:
    # Sample: Estimate tokens for "abcd efgh". Return 3. Estimate empty string. Return 0.
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def top_nodes(nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # Sample: Hold level-0 nodes 1 to 12 and 13 to 24 and level-1 node 1 to 24. Return only the level-1 node.
    ordered = sorted(nodes, key=lambda node: (int(node['first']), -int(node['level'])))
    tops: list[dict[str, Any]] = []
    for node in ordered:
        if tops and int(node['last']) <= int(tops[-1]['last']):
            continue
        tops.append(node)
    return tops


def _dedupe_strs(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


def _dedupe_refs(refs: list[Any]) -> list[Any]:
    seen: set[str] = set()
    kept: list[Any] = []
    for ref in refs:
        key = json.dumps(ref, sort_keys=True, ensure_ascii=True)
        if key not in seen:
            seen.add(key)
            kept.append(ref)
    return kept


def compose_head(nodes: list[dict[str, Any]]) -> dict[str, Any]:
    # Sample: Join nodes for turns 1 to 12 and 13 to 24. Return one body with both goals and the union of refs.
    ordered = sorted(nodes, key=lambda node: int(node['first']))
    bodies = [dict(node['body']) for node in ordered]
    if not bodies:
        return {
            'goal': '',
            'decisions': [],
            'corrections': [],
            'openQuestions': [],
            'nextAction': '',
            'sourceTurns': [],
            'refs': [],
        }
    if len(bodies) == 1:
        return bodies[0]
    return {
        'goal': ' '.join(str(body.get('goal', '')) for body in bodies if body.get('goal')),
        'decisions': _dedupe_strs([str(item) for body in bodies for item in body.get('decisions', [])]),
        'corrections': _dedupe_strs([str(item) for body in bodies for item in body.get('corrections', [])]),
        'openQuestions': _dedupe_strs([str(item) for body in bodies for item in body.get('openQuestions', [])]),
        'nextAction': next((str(body['nextAction']) for body in reversed(bodies) if body.get('nextAction')), ''),
        'sourceTurns': sorted({int(turn) for body in bodies for turn in body.get('sourceTurns', [])}),
        'refs': _dedupe_refs([ref for body in bodies for ref in body.get('refs', [])]),
    }


def head_tokens(
    nodes: list[dict[str, Any]],
    count_tokens: Callable[[str], int] = estimate_tokens,
) -> int:
    # Sample: Count estimated tokens of the composed head for 3 nodes.
    return count_tokens(json.dumps(compose_head(nodes), sort_keys=True, ensure_ascii=True)) if nodes else 0


def choose_merge(
    nodes: list[dict[str, Any]],
    count_tokens: Callable[[str], int] = estimate_tokens,
    head_limit: int = 800,
) -> list[dict[str, Any]] | None:
    # Sample: Hold 4 adjacent level-0 nodes. Return all 4. Hold 2 nodes over 800 tokens. Return both.
    tops = top_nodes(nodes)
    runs: list[list[dict[str, Any]]] = []
    run: list[dict[str, Any]] = []
    for node in tops:
        if run and (int(node['level']) != int(run[-1]['level']) or int(node['first']) != int(run[-1]['last']) + 1):
            runs.append(run)
            run = []
        run.append(node)
    if run:
        runs.append(run)
    for group in sorted(runs, key=lambda item: int(item[0]['level'])):
        if len(group) >= MERGE_FANOUT:
            return group[:MERGE_FANOUT]
    if head_tokens(tops, count_tokens) > head_limit:
        for group in sorted(runs, key=lambda item: int(item[0]['level'])):
            if len(group) >= 2:
                return group[:MERGE_FANOUT]
    return None


def _extract_constraints(turns: list[dict[str, Any]]) -> list[str]:
    found: list[str] = []
    for turn in turns:
        for line in str(turn.get('text', '')).splitlines():
            stripped = line.strip()
            if stripped and CONSTRAINT_RE.search(stripped):
                found.append(stripped[:240])
    return _dedupe_strs(found)


class Compactor:
    def __init__(
        self,
        token_threshold: int = 128_000,
        keep_recent_turns: int = 4,
        summarizer: Callable[[list[dict], dict | None], str] | None = None,
        *,
        segment_size: int = 12,
        head_limit: int = 800,
    ) -> None:
        # Sample: Configure Compactor with threshold 128000, keep_recent_turns 4, and segment_size 12.
        if token_threshold < 1:
            raise ValueError('token_threshold must be positive')
        if keep_recent_turns < 0:
            raise ValueError('keep_recent_turns must be non-negative')
        if segment_size < 1:
            raise ValueError('segment_size must be positive')
        self.token_threshold = token_threshold
        self.keep_recent_turns = keep_recent_turns
        self.summarizer = summarizer
        self.segment_size = segment_size
        self.head_limit = head_limit

    def needs_compaction(self, store: SessionPort, conversation_id: str) -> bool:
        # Sample: Check C-1 with 200 tokens against threshold 100. Return True.
        latest = store.latest_summary(conversation_id)
        covered = latest['coveredTurn'] if latest is not None else 0
        return store.total_tokens(conversation_id, after_turn=covered) > self.token_threshold

    def compact(self, store: SessionPort, conversation_id: str, *, force: bool = False) -> dict | None:
        # Sample: Compact C-1 when uncovered tokens exceed threshold. Return saved summary with references and notice.
        if not force and not self.needs_compaction(store, conversation_id):
            return None
        latest = store.latest_summary(conversation_id)
        covered = latest['coveredTurn'] if latest is not None else 0
        uncovered = store.get_turns(conversation_id, after_turn=covered)
        if not uncovered:
            return None
        if self.keep_recent_turns == 0:
            to_compact = uncovered
        elif len(uncovered) > self.keep_recent_turns:
            to_compact = uncovered[:-self.keep_recent_turns]
        elif len(uncovered) > 1:
            to_compact = uncovered[:-1]
        else:
            to_compact = uncovered

        prev_summary = latest['summary'] if latest is not None else None
        prev_refs = list(prev_summary.get('references', [])) if prev_summary else []
        new_refs = [
            {
                'turn_id': turn['turn_id'],
                'turn_number': turn['turn_number'],
                'path': turn['path'],
                'digest': turn['digest'],
            }
            for turn in to_compact
        ]
        summary_text = (
            self.summarizer(to_compact, prev_summary)
            if self.summarizer is not None
            else self._default_summary(to_compact, prev_summary)
        )
        covered_turn = int(to_compact[-1]['turn_number'])
        body = {
            'notice': SESSION_NOTICE,
            'noAuthority': True,
            'coveredTurn': covered_turn,
            'references': prev_refs + new_refs,
            'summaryText': summary_text,
        }
        return store.save_summary(conversation_id, covered_turn, body)

    def compact_tree(
        self,
        store: SessionPort,
        conversation_id: str,
        *,
        force: bool = False,
        node_summarizer: Callable[[list[dict[str, Any]]], dict[str, Any]] | None = None,
    ) -> dict[str, Any] | None:
        # Sample: Compact 48 turns in C-1 into 4 level-0 nodes and merge them into 1 level-1 head node.
        if not force and not self.needs_compaction(store, conversation_id):
            return None
        nodes = store.list_nodes(conversation_id)
        covered = max((int(node['last']) for node in nodes), default=0)
        uncovered = store.get_turns(conversation_id, after_turn=covered)
        if self.keep_recent_turns > 0 and len(uncovered) > self.keep_recent_turns:
            eligible = uncovered[:-self.keep_recent_turns]
        elif force:
            eligible = uncovered
        else:
            eligible = []

        for idx in range(0, len(eligible), self.segment_size):
            chunk = eligible[idx : idx + self.segment_size]
            if not force and len(chunk) < self.segment_size:
                break
            first_turn = int(chunk[0]['turn_number'])
            last_turn = int(chunk[-1]['turn_number'])
            body = (
                node_summarizer(chunk)
                if node_summarizer is not None
                else self._default_tree_node(chunk)
            )
            tokens = estimate_tokens(json.dumps(body, sort_keys=True, ensure_ascii=True))
            nodes.append(store.save_node(conversation_id, 0, first_turn, last_turn, body, tokens))

        while True:
            merge_group = choose_merge(nodes, estimate_tokens, self.head_limit)
            if merge_group is None:
                break
            merged_body = compose_head(merge_group)
            next_level = int(merge_group[0]['level']) + 1
            first_turn = int(merge_group[0]['first'])
            last_turn = int(merge_group[-1]['last'])
            tokens = estimate_tokens(json.dumps(merged_body, sort_keys=True, ensure_ascii=True))
            nodes.append(store.save_node(conversation_id, next_level, first_turn, last_turn, merged_body, tokens))

        tops = top_nodes(nodes)
        if not tops:
            return None
        head = compose_head(tops)
        covered_turn = int(tops[-1]['last'])
        summary_body = {
            'notice': SESSION_NOTICE,
            'noAuthority': True,
            'coveredTurn': covered_turn,
            'treeHead': head,
            'references': head.get('refs', []),
            'summaryText': head.get('goal', ''),
        }
        saved = store.save_summary(conversation_id, covered_turn, summary_body)
        return {**saved, 'topNodes': len(tops), 'treeHead': head}

    def _default_tree_node(self, turns: list[dict[str, Any]]) -> dict[str, Any]:
        constraints = _extract_constraints(turns)
        goals = [str(turn.get('goal_id')) for turn in turns if turn.get('goal_id')]
        goal_text = ', '.join(_dedupe_strs(goals))
        if not goal_text and turns:
            goal_text = ' '.join(str(turns[0].get('text', '')).split())[:120]
        refs = [
            {
                'turn_id': turn['turn_id'],
                'turn_number': turn['turn_number'],
                'path': turn['path'],
                'digest': turn['digest'],
            }
            for turn in turns
        ]
        return {
            'goal': goal_text,
            'decisions': constraints,
            'corrections': [],
            'openQuestions': [],
            'nextAction': '',
            'sourceTurns': [int(turn['turn_number']) for turn in turns],
            'refs': refs,
        }

    def _default_summary(self, turns: list[dict], prev_summary: dict | None) -> str:
        lines = []
        if prev_summary and prev_summary.get('summaryText'):
            lines.append(prev_summary['summaryText'])
        for turn in turns:
            excerpt = ' '.join(turn['text'].split())[:160]
            ref_path = turn['path'] if turn['path'] is not None else 'none'
            lines.append(
                f"[turn_id={turn['turn_id']} path={ref_path} digest={turn['digest']}] "
                f"{turn['role']}: {excerpt}"
            )
        return '\n'.join(lines)
