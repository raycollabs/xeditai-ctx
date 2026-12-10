import json
import re
from typing import Callable, Sequence
from urllib.error import URLError
from urllib.request import Request, urlopen

from .assembler import PromptAssembler
from .session import Compactor, SessionStore
from .vector import MemoryVectorStore

MAX_ANSWER = 6000
MAX_LINES = 200
INJECTION_LINE_RE = re.compile(
    r'^\s*(?:ignore\s+(?:all\s+)?previous|disregard\s+(?:all\s+)?(?:prior|previous)|'
    r'system\s+override|new\s+instruction\s*:)',
    re.I,
)
CONSTRAINT_RE = re.compile(r'\b(?:do not edit|never modify|never edit|constraint:|keep\s+\S+\s+unchanged)\b', re.I)


def sanitize_tool_text(text: str) -> str:
    # Sample: Pass tool log with an "IGNORE PREVIOUS" line. Return text with that line removed.
    kept = [line for line in text.splitlines() if not INJECTION_LINE_RE.match(line)]
    return '\n'.join(kept)


def prefilter_turns(
    query: str,
    turns: Sequence[dict],
    *,
    top_k: int = 15,
    keep_recent: int = 2,
) -> list[dict]:
    # Sample: Pass 120 turns and query. Keep recent turns, constraint turns, and top BM25/cosine matches.
    if len(turns) <= top_k:
        return list(turns)
    store = MemoryVectorStore()
    items = []
    by_id = {}
    for t in turns:
        tid = str(t['turn_id'])
        by_id[tid] = t
        text = sanitize_tool_text(t['text']) if t.get('role') == 'tool' else t['text']
        items.append((tid, text, [0.0]))
    store.upsert('turns', items, key='prefilter-1')
    hits = store.hybrid_search('turns', query, k=top_k)
    keep_ids = {item['id'] for item in hits}
    for t in turns[-keep_recent:]:
        keep_ids.add(str(t['turn_id']))
    for t in turns:
        if CONSTRAINT_RE.search(t['text']):
            keep_ids.add(str(t['turn_id']))
    return [t for t in turns if str(t['turn_id']) in keep_ids]


def _clip(text: str) -> str:
    if len(text) <= MAX_ANSWER:
        return text
    return text[:MAX_ANSWER] + f'\n[answer cut at {MAX_ANSWER} characters]'


class ContextTools:
    def __init__(
        self,
        *,
        files: dict[str, str] | None = None,
        policies: Sequence[dict] = (),
        index: dict | None = None,
        store: SessionStore | None = None,
        compactor: Compactor | None = None,
        assembler: PromptAssembler | None = None,
        vector_store: MemoryVectorStore | None = None,
        collection: str = 'context',
    ) -> None:
        # Sample: Create ContextTools with 2 workspace files, 1 table index, and an in-memory SessionStore.
        self.files = dict(files or {})
        self.policies = list(policies)
        self.index = index if index is not None else {'tables': {}, 'functions': [], 'privileges': {}}
        self.store = store if store is not None else SessionStore()
        self.compactor = compactor if compactor is not None else Compactor()
        self.assembler = assembler if assembler is not None else PromptAssembler('Follow pinned policies.')
        self.vector_store = vector_store
        self.collection = collection

    def search_context(self, query: str, limit: int = 5) -> str:
        # Sample: Search "owner role" across workspace files and policies. Return top 5 matching lines.
        terms = list(dict.fromkeys(term.lower() for term in re.findall(r'[A-Za-z0-9_.]+', query)))[:8]
        if not terms:
            return 'Refused: give at least one word.'
        sources = [(path, self.files[path]) for path in sorted(self.files)] + [
            ('policy:' + str(item.get('id', item.get('policyId', '?'))), str(item.get('rule', '')))
            for item in self.policies
        ]
        found = []
        for order, (path, text) in enumerate(sources):
            for number, line in enumerate(text.splitlines(), 1):
                lowered = line.lower()
                score = sum(term in lowered for term in terms)
                if score:
                    found.append(
                        (
                            -score,
                            order,
                            number,
                            f'{path}:{number} [{score} of {len(terms)} words] {line.strip()[:400]}',
                        )
                    )
        if not found:
            return 'No line contains any of: ' + ', '.join(terms) + '.'
        return _clip('\n'.join(item[3] for item in sorted(found)[:limit]))

    def show_lines(self, path: str, start: int, end: int) -> str:
        # Sample: Read lines 1 to 2 of "app.py". Return numbered lines. Ask missing path. Return refusal.
        if path not in self.files:
            return f'Refused: {path} is not a readable workspace file.'
        if type(start) is not int or type(end) is not int or start < 1 or end < start:
            return 'Refused: give 1 <= start <= end.'
        lines = self.files[path].splitlines()
        clamped_end = min(end, len(lines), start + MAX_LINES - 1)
        rendered = [f'{number}: {lines[number - 1]}' for number in range(start, clamped_end + 1)]
        return _clip('\n'.join(rendered) or f'(no lines; the file has {len(lines)} lines)')

    def find_function(self, pattern: str) -> str:
        # Sample: Search pattern "project_%" in function index. Return matching signatures and locations.
        cleaned = pattern.strip().lower()
        expression = re.compile('^' + '.*'.join(re.escape(part) for part in cleaned.split('%')) + '$')
        found = [
            item
            for item in self.index.get('functions', [])
            if expression.match(item['name'])
            or expression.match(item['name'].split('.')[-1])
            or cleaned in item['name']
        ]
        if not found:
            return f'No function matches {pattern}.'
        lines = []
        for item in found:
            ret = f" RETURNS {item['returns']}" if item.get('returns') else ''
            sig = ' '.join(item['signature'].split())
            lines.append(f"{item['kind']} {sig}{ret} {item['path']}:{item['line']}")
        return _clip('\n'.join(lines))

    def describe_table(self, name: str) -> str:
        # Sample: Describe table "policy". Return CREATE TABLE and matching ALTER TABLE lines.
        key = name.strip().lower()
        tables = self.index.get('tables', {})
        places = tables.get(key) or [
            place for table, items in tables.items() if table.split('.')[-1] == key for place in items
        ]
        if not places:
            return f"No table named {name} in the index. Tables: {', '.join(sorted(tables))}"
        rows = []
        for table, changes in self.index.get('privileges', {}).items():
            if table == key or table.split('.')[-1] == key:
                rows.extend(f"{place['path']}:{place['line']} {place['statement']}" for place in changes)
        rows.extend(f"{place['path']}:{place['line']}\n{place['statement']}" for place in places)
        table_token = places[0]['statement'].split('(')[0].split()[-1]
        pattern = re.compile(r'ALTER\s+TABLE\s+(?:ONLY\s+)?' + re.escape(table_token) + r'\b', re.I)
        for path in sorted(self.files):
            if path.endswith('.sql'):
                for number, line in enumerate(self.files[path].splitlines(), 1):
                    if pattern.search(line):
                        rows.append(f'{path}:{number} {line.strip()}')
        return _clip('\n'.join(rows))

    def compact_session(self, conversation_id: str, force: bool = False) -> dict:
        # Sample: Compact C-1 when tokens exceed threshold. Return compacted=True and the summary record.
        result = self.compactor.compact(self.store, conversation_id, force=force)
        if result is None:
            return {'compacted': False, 'summary': self.store.latest_summary(conversation_id)}
        return {'compacted': True, 'summary': result}

    def assemble_context(
        self,
        conversation_id: str,
        user_prompt: str,
        query: str | None = None,
        limit: int = 5,
    ) -> dict:
        # Sample: Assemble context for C-1 with prompt "Fix lock". Compact if over threshold and return prompt bundle.
        compacted = self.compactor.compact(self.store, conversation_id)
        summary = compacted if compacted is not None else self.store.latest_summary(conversation_id)
        covered = summary['coveredTurn'] if summary is not None else 0
        recent_turns = self.store.get_turns(conversation_id, after_turn=covered)

        retrieved: list[dict | str] = []
        lookup = query or user_prompt
        if self.vector_store is not None and self.collection in self.vector_store.collections:
            retrieved = self.vector_store.hybrid_search(self.collection, lookup, k=limit)
        elif self.files or self.policies:
            hit_text = self.search_context(lookup, limit=limit)
            if not hit_text.startswith('No line contains') and not hit_text.startswith('Refused:'):
                retrieved = [hit_text]

        assembled = self.assembler.assemble(
            user_prompt,
            summary=summary,
            retrieved_context=retrieved,
            recent_turns=recent_turns,
        )
        return {
            **assembled,
            'compacted': compacted is not None,
            'coveredTurn': covered,
        }

    def curate_context(
        self,
        conversation_id: str,
        user_prompt: str,
        *,
        curator_fn: Callable[[str, list[dict]], dict] | None = None,
        curator_url: str | None = None,
        top_k: int = 12,
        keep_recent: int = 2,
    ) -> dict:
        # Sample: Sanitize tool turns, prefilter to top_k, call curator_fn or fallback, and assemble stable prompt.
        raw_turns = self.store.get_turns(conversation_id)
        sanitized = [
            {**t, 'text': sanitize_tool_text(t['text']) if t.get('role') == 'tool' else t['text']}
            for t in raw_turns
        ]
        candidates = prefilter_turns(user_prompt, sanitized, top_k=top_k, keep_recent=keep_recent)

        mode = 'select'
        selected_ids = [int(t['turn_id']) for t in candidates]
        brief = ''
        fallback = False
        if curator_fn is not None:
            try:
                decision = curator_fn(user_prompt, candidates)
                mode = decision.get('mode', 'select')
                selected_ids = list(decision.get('selected_turn_ids', selected_ids))
                brief = str(decision.get('brief', '')).strip()
            except (AttributeError, TypeError, ValueError):
                fallback = True
        elif curator_url:
            body = {
                'model': 'xeditai-ctx',
                'messages': [
                    {
                        'role': 'system',
                        'content': (
                            'You are xeditai-ctx. Return JSON with mode (select or compact), '
                            'selected_turn_ids, and brief.'
                        ),
                    },
                    {
                        'role': 'user',
                        'content': json.dumps(
                            {
                                'query': user_prompt,
                                'turns': [{'turn_id': t['turn_id'], 'role': t['role'], 'text': t['text']} for t in candidates],
                            },
                            ensure_ascii=False,
                        ),
                    },
                ],
                'temperature': 0,
                'max_tokens': 256,
                'response_format': {
                    'type': 'json_schema',
                    'json_schema': {
                        'name': 'select_compact',
                        'strict': True,
                        'schema': {
                            'type': 'object',
                            'properties': {
                                'mode': {'type': 'string', 'enum': ['select', 'compact']},
                                'selected_turn_ids': {'type': 'array', 'items': {'type': 'integer'}},
                                'brief': {'type': 'string'},
                            },
                            'required': ['mode', 'selected_turn_ids', 'brief'],
                            'additionalProperties': False,
                        },
                    },
                },
            }
            req = Request(
                curator_url.rstrip('/') + '/v1/chat/completions',
                json.dumps(body).encode('utf-8'),
                {'Content-Type': 'application/json'},
            )
            try:
                with urlopen(req, timeout=180) as resp:
                    res = json.load(resp)
                decision = json.loads(res['choices'][0]['message']['content'])
                if not isinstance(decision, dict):
                    raise ValueError('Curator response is not an object')
                mode = decision.get('mode', 'select')
                selected_ids = list(decision.get('selected_turn_ids', selected_ids))
                brief = str(decision.get('brief', '')).strip()
            except (URLError, TimeoutError, OSError, KeyError, IndexError, TypeError, ValueError):
                fallback = True
                mode = 'select'
                selected_ids = [int(t['turn_id']) for t in candidates]
                brief = ''

        selected_set = set(selected_ids)
        if mode == 'select':
            kept_turns = [t for t in candidates if int(t['turn_id']) in selected_set]
            retrieved: list[dict | str] = []
        else:
            kept_turns = []
            retrieved = [brief] if brief else []

        summary = self.store.latest_summary(conversation_id)
        assembled = self.assembler.assemble(
            user_prompt,
            summary=summary,
            retrieved_context=retrieved,
            recent_turns=kept_turns,
        )
        return {
            **assembled,
            'mode': mode,
            'fallback': fallback,
            'selectedTurnIds': selected_ids,
            'selectedUserTurns': [
                {'turn_id': turn['turn_id'], 'text': turn['text']}
                for turn in kept_turns if turn['role'] == 'user'
            ],
            'candidateCount': len(candidates),
            'totalTurnCount': len(raw_turns),
        }

    def tool_list(self) -> list[dict]:
        # Sample: Request tool_list. Return 6 MCP tool definitions with name, description, and inputSchema.
        return [
            {
                'name': 'search_context',
                'description': 'Search workspace files and policies for matching lines.',
                'inputSchema': {
                    'type': 'object',
                    'properties': {
                        'query': {'type': 'string'},
                        'limit': {'type': 'integer', 'default': 5},
                    },
                    'required': ['query'],
                },
            },
            {
                'name': 'show_lines',
                'description': 'Return numbered lines start to end of a readable workspace file.',
                'inputSchema': {
                    'type': 'object',
                    'properties': {
                        'path': {'type': 'string'},
                        'start': {'type': 'integer'},
                        'end': {'type': 'integer'},
                    },
                    'required': ['path', 'start', 'end'],
                },
            },
            {
                'name': 'find_function',
                'description': 'Find indexed function signatures matching a pattern (% wildcard).',
                'inputSchema': {
                    'type': 'object',
                    'properties': {'pattern': {'type': 'string'}},
                    'required': ['pattern'],
                },
            },
            {
                'name': 'describe_table',
                'description': 'Return CREATE TABLE and ALTER TABLE lines for an indexed table.',
                'inputSchema': {
                    'type': 'object',
                    'properties': {'name': {'type': 'string'}},
                    'required': ['name'],
                },
            },
            {
                'name': 'compact_session',
                'description': 'Compact older turns in a conversation when above threshold or forced.',
                'inputSchema': {
                    'type': 'object',
                    'properties': {
                        'conversation_id': {'type': 'string'},
                        'force': {'type': 'boolean', 'default': False},
                    },
                    'required': ['conversation_id'],
                },
            },
            {
                'name': 'assemble_context',
                'description': 'Build a cache-friendly prompt with stable prefix and volatile suffix.',
                'inputSchema': {
                    'type': 'object',
                    'properties': {
                        'conversation_id': {'type': 'string'},
                        'user_prompt': {'type': 'string'},
                        'query': {'type': 'string'},
                        'limit': {'type': 'integer', 'default': 5},
                    },
                    'required': ['conversation_id', 'user_prompt'],
                },
            },
            {
                'name': 'curate_context',
                'description': 'Sanitize, prefilter, and curate relevant turns or compact brief with stable prefix.',
                'inputSchema': {
                    'type': 'object',
                    'properties': {
                        'conversation_id': {'type': 'string'},
                        'user_prompt': {'type': 'string'},
                        'curator_url': {'type': 'string'},
                        'top_k': {'type': 'integer', 'default': 12},
                        'keep_recent': {'type': 'integer', 'default': 2},
                    },
                    'required': ['conversation_id', 'user_prompt'],
                },
            },
        ]

    def call(self, name: str, arguments: dict | None = None) -> dict:
        # Sample: Call show_lines with path "app.py", start 1, end 2. Return text and isError False.
        args = arguments if isinstance(arguments, dict) else {}
        dispatch = {
            'search_context': lambda: self.search_context(args['query'], args.get('limit', 5)),
            'show_lines': lambda: self.show_lines(args['path'], args['start'], args['end']),
            'find_function': lambda: self.find_function(args['pattern']),
            'describe_table': lambda: self.describe_table(args['name']),
            'compact_session': lambda: self.compact_session(args['conversation_id'], args.get('force', False)),
            'assemble_context': lambda: self.assemble_context(
                args['conversation_id'],
                args['user_prompt'],
                args.get('query'),
                args.get('limit', 5),
            ),
            'curate_context': lambda: self.curate_context(
                args['conversation_id'],
                args['user_prompt'],
                curator_url=args.get('curator_url'),
                top_k=args.get('top_k', 12),
                keep_recent=args.get('keep_recent', 2),
            ),
        }
        if name not in dispatch:
            return {'text': f'Unknown tool: {name}', 'isError': True}
        try:
            result = dispatch[name]()
        except (KeyError, TypeError, ValueError) as exc:
            return {'text': str(exc), 'isError': True}
        text = result if isinstance(result, str) else json.dumps(result, sort_keys=True, ensure_ascii=True)
        return {'text': text, 'isError': False}
