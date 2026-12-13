import ast
import re
from collections import deque
from collections.abc import Mapping, Sequence
from typing import Any

from .sanitizer import CONSTRAINT_RE, sanitize_tool_text
from .stores.memory import MemoryVectorStore
from .stores.postgres import PostgresContextStore
from .stores.sqlite import SqliteContextStore

_CREATE_TABLE_RE = re.compile(
    r'CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?([A-Za-z0-9_.]+)\s*\((.*?)\)\s*;',
    re.IGNORECASE | re.DOTALL,
)
_REFERENCES_RE = re.compile(r'REFERENCES\s+([A-Za-z0-9_.]+)', re.IGNORECASE)
_CREATE_FUNC_RE = re.compile(
    r'CREATE\s+(?:OR\s+REPLACE\s+)?FUNCTION\s+([A-Za-z0-9_.]+)\s*\(([^)]*)\)',
    re.IGNORECASE,
)
_RENAME_RE = re.compile(
    r'\b([A-Za-z_][A-Za-z0-9_]*)\s+(?:renamed\s+to|replaced\s+by|superseded\s+by)\s+([A-Za-z_][A-Za-z0-9_]*)\b',
    re.IGNORECASE,
)


def _module_name_from_path(path: str) -> str:
    clean = path.replace('\\', '/').removesuffix('.py').removesuffix('/__init__')
    return clean.replace('/', '.')


class OntologyGraph:
    def __init__(self, store: SqliteContextStore | PostgresContextStore, *, namespace: str = 'default') -> None:
        # Sample: Bind OntologyGraph to context store under namespace "default".
        self.store = store
        self.namespace = namespace

    def upsert_node(self, node: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
        # Sample: Upsert ontology node "jwt_guard" and return (node, conflict_or_None).
        return self.store.upsert_ontology_node({'namespace': self.namespace, **node})

    def upsert_edge(self, edge: dict[str, Any]) -> dict[str, Any]:
        # Sample: Upsert directed edge between two ontology node IDs.
        return self.store.upsert_ontology_edge(edge)

    def draft_from_python(self, files: Mapping[str, str]) -> dict[str, Any]:
        # Sample: Parse 2 Python files with AST. Draft module, class, function nodes and depends_on edges.
        drafted_nodes: list[dict[str, Any]] = []
        conflicts: list[dict[str, Any]] = []
        module_nodes: dict[str, dict[str, Any]] = {}
        imports_by_mod: list[tuple[str, str, str]] = []

        for path in sorted(files):
            if not path.endswith('.py'):
                continue
            source = files[path]
            try:
                tree = ast.parse(source)
            except SyntaxError:
                continue

            mod_name = _module_name_from_path(path)
            mod_node, conflict = self.upsert_node(
                {
                    'node_type': 'module',
                    'canonical_name': mod_name,
                    'aliases': [path],
                    'definition': f'Python module at {path}',
                    'source_kind': 'code',
                    'physical_refs': [{'path': path, 'line': 1}],
                    'status': 'draft',
                    'confidence': 0.7,
                }
            )
            module_nodes[mod_name] = mod_node
            drafted_nodes.append(mod_node)
            if conflict is not None:
                conflicts.append(conflict)

            for stmt in tree.body:
                if isinstance(stmt, ast.Import):
                    for alias in stmt.names:
                        imports_by_mod.append((mod_name, alias.name, path))
                elif isinstance(stmt, ast.ImportFrom) and stmt.module:
                    imports_by_mod.append((mod_name, stmt.module, path))
                elif isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    kind = 'entity' if isinstance(stmt, ast.ClassDef) else 'api'
                    node, sym_conflict = self.upsert_node(
                        {
                            'node_type': kind,
                            'canonical_name': f'{mod_name}.{stmt.name}',
                            'aliases': [stmt.name],
                            'definition': f'{type(stmt).__name__} {stmt.name} in {path}:{stmt.lineno}',
                            'source_kind': 'code',
                            'physical_refs': [{'path': path, 'line': stmt.lineno, 'symbol': stmt.name}],
                            'status': 'draft',
                            'confidence': 0.75,
                        }
                    )
                    drafted_nodes.append(node)
                    if sym_conflict is not None:
                        conflicts.append(sym_conflict)
                    self.upsert_edge(
                        {
                            'from_node_id': mod_node['node_id'],
                            'to_node_id': node['node_id'],
                            'relation': 'defines',
                            'evidence': [{'path': path, 'line': stmt.lineno}],
                        }
                    )

        for src_mod, imported, path in imports_by_mod:
            target = next(
                (
                    node
                    for name, node in module_nodes.items()
                    if name == imported or name.endswith('.' + imported)
                ),
                None,
            )
            if target is not None and src_mod in module_nodes and target['node_id'] != module_nodes[src_mod]['node_id']:
                self.upsert_edge(
                    {
                        'from_node_id': module_nodes[src_mod]['node_id'],
                        'to_node_id': target['node_id'],
                        'relation': 'depends_on',
                        'evidence': [{'path': path}],
                    }
                )
        return {'nodes': drafted_nodes, 'conflicts': conflicts}

    def draft_from_sql(self, files: Mapping[str, str]) -> dict[str, Any]:
        # Sample: Parse CREATE TABLE and REFERENCES from SQL DDL. Draft table nodes and foreign-key edges.
        drafted_nodes: list[dict[str, Any]] = []
        conflicts: list[dict[str, Any]] = []
        table_nodes: dict[str, dict[str, Any]] = {}
        pending_refs: list[tuple[str, str, str]] = []

        for path in sorted(files):
            if not path.endswith('.sql'):
                continue
            sql_text = files[path]
            for match in _CREATE_TABLE_RE.finditer(sql_text):
                table_name = match.group(1).lower()
                body = ' '.join(match.group(2).split())
                line = sql_text[: match.start()].count('\n') + 1
                node, conflict = self.upsert_node(
                    {
                        'node_type': 'table',
                        'canonical_name': table_name,
                        'aliases': [table_name.split('.')[-1]],
                        'definition': f'SQL table {table_name} defined at {path}:{line}',
                        'expression': f'CREATE TABLE {table_name} ({body[:240]})',
                        'source_kind': 'sql_ddl',
                        'physical_refs': [{'path': path, 'line': line}],
                        'status': 'draft',
                        'confidence': 0.85,
                    }
                )
                table_nodes[table_name] = node
                table_nodes[table_name.split('.')[-1]] = node
                drafted_nodes.append(node)
                if conflict is not None:
                    conflicts.append(conflict)
                for ref_match in _REFERENCES_RE.finditer(body):
                    pending_refs.append((table_name, ref_match.group(1).lower(), path))

            for fmatch in _CREATE_FUNC_RE.finditer(sql_text):
                fn_name = fmatch.group(1).lower()
                line = sql_text[: fmatch.start()].count('\n') + 1
                node, conflict = self.upsert_node(
                    {
                        'node_type': 'api',
                        'canonical_name': fn_name,
                        'aliases': [fn_name.split('.')[-1]],
                        'definition': f'SQL function {fn_name}({fmatch.group(2).strip()}) at {path}:{line}',
                        'source_kind': 'sql_ddl',
                        'physical_refs': [{'path': path, 'line': line}],
                        'status': 'draft',
                        'confidence': 0.8,
                    }
                )
                drafted_nodes.append(node)
                if conflict is not None:
                    conflicts.append(conflict)

        for src_table, dst_table, path in pending_refs:
            src_node = table_nodes.get(src_table)
            dst_node = table_nodes.get(dst_table) or table_nodes.get(dst_table.split('.')[-1])
            if src_node is not None and dst_node is not None and src_node['node_id'] != dst_node['node_id']:
                self.upsert_edge(
                    {
                        'from_node_id': src_node['node_id'],
                        'to_node_id': dst_node['node_id'],
                        'relation': 'references',
                        'evidence': [{'path': path}],
                    }
                )
        return {'nodes': drafted_nodes, 'conflicts': conflicts}

    def draft_from_turns(self, turns: Sequence[dict[str, Any]]) -> dict[str, Any]:
        # Sample: Extract constraints and symbol renames from conversation turns into draft ontology nodes and edges.
        drafted_nodes: list[dict[str, Any]] = []
        conflicts: list[dict[str, Any]] = []
        for turn in turns:
            text = sanitize_tool_text(str(turn.get('text', '')))
            path = turn.get('path')
            for line in text.splitlines():
                stripped = line.strip()
                if not stripped:
                    continue
                if CONSTRAINT_RE.search(stripped):
                    name = f"invariant:{path or 'global'}:{abs(hash(stripped)) % 100000}"
                    node, conflict = self.upsert_node(
                        {
                            'node_type': 'invariant',
                            'canonical_name': name,
                            'aliases': [str(path)] if path else [],
                            'definition': stripped[:280],
                            'expression': stripped[:280],
                            'source_kind': 'conversation',
                            'physical_refs': [{'turn_number': turn.get('turn_number'), 'path': path}],
                            'status': 'draft',
                            'confidence': 0.7,
                        }
                    )
                    drafted_nodes.append(node)
                    if conflict is not None:
                        conflicts.append(conflict)
                rmatch = _RENAME_RE.search(stripped)
                if rmatch:
                    old_sym, new_sym = rmatch.group(1), rmatch.group(2)
                    old_node, c1 = self.upsert_node(
                        {
                            'node_type': 'entity',
                            'canonical_name': old_sym,
                            'definition': f'Legacy symbol {old_sym} superseded by {new_sym}',
                            'source_kind': 'conversation',
                            'status': 'draft',
                            'confidence': 0.65,
                        }
                    )
                    new_node, c2 = self.upsert_node(
                        {
                            'node_type': 'entity',
                            'canonical_name': new_sym,
                            'aliases': [old_sym],
                            'definition': f'Active symbol {new_sym} replacing {old_sym}',
                            'source_kind': 'conversation',
                            'status': 'draft',
                            'confidence': 0.8,
                        }
                    )
                    drafted_nodes.extend([old_node, new_node])
                    for c in (c1, c2):
                        if c is not None:
                            conflicts.append(c)
                    self.upsert_edge(
                        {
                            'from_node_id': new_node['node_id'],
                            'to_node_id': old_node['node_id'],
                            'relation': 'supersedes',
                            'evidence': [{'turn_number': turn.get('turn_number')}],
                        }
                    )
        return {'nodes': drafted_nodes, 'conflicts': conflicts}

    def lookup(
        self,
        query: str,
        *,
        status: str | None = None,
        node_type: str | None = None,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        # Sample: Search ontology nodes for "orders table". Return top matching nodes ranked by BM25.
        nodes = [
            n
            for n in self.store.list_ontology_nodes(namespace=self.namespace, status=status, node_type=node_type)
            if n['status'] != 'deprecated'
        ]
        if not nodes or limit <= 0:
            return []
        vec = MemoryVectorStore()
        by_id: dict[str, dict[str, Any]] = {}
        docs: list[tuple[str, str, list[float]]] = []
        for node in nodes:
            nid = str(node['node_id'])
            by_id[nid] = node
            text = f"{node['canonical_name']} {' '.join(node['aliases'])} {node['definition']} {node['expression'] or ''}"
            docs.append((nid, text, [0.0]))
        vec.upsert('ontology', docs, key='lookup')
        hits = vec.hybrid_search('ontology', query, k=min(limit, len(docs)))
        return [
            {**by_id[hit['id']], 'searchScore': hit['score']}
            for hit in hits
            if float(hit['score']) > 0.0
        ]

    def _resolve_node(self, name_or_id: str) -> dict[str, Any] | None:
        nodes = self.store.list_ontology_nodes(namespace=self.namespace)
        lowered = name_or_id.lower()
        for node in nodes:
            if node['node_id'] == name_or_id or node['canonical_name'].lower() == lowered:
                return node
        for node in nodes:
            if any(alias.lower() == lowered for alias in node['aliases']):
                return node
        return None

    def _adjacency(self) -> tuple[dict[str, dict[str, Any]], dict[str, list[tuple[str, str, str]]]]:
        nodes = {n['node_id']: n for n in self.store.list_ontology_nodes(namespace=self.namespace)}
        adj: dict[str, list[tuple[str, str, str]]] = {nid: [] for nid in nodes}
        for edge in self.store.list_ontology_edges():
            if edge['status'] == 'deprecated':
                continue
            src, dst, rel = edge['from_node_id'], edge['to_node_id'], edge['relation']
            if src in adj and dst in nodes:
                adj[src].append((dst, rel, 'out'))
            if dst in adj and src in nodes:
                adj[dst].append((src, rel, 'in'))
        return nodes, adj

    def graph_related(self, canonical_name: str, *, max_hops: int = 2) -> list[dict[str, Any]]:
        # Sample: Traverse up to 2 hops from node "app.orders". Return connected nodes with hop count and relation.
        start = self._resolve_node(canonical_name)
        if start is None or max_hops < 1:
            return []
        nodes, adj = self._adjacency()
        visited = {start['node_id']}
        queue: deque[tuple[str, int, str]] = deque([(start['node_id'], 0, '')])
        related: list[dict[str, Any]] = []
        while queue:
            cur_id, depth, via_rel = queue.popleft()
            if depth > 0:
                related.append({**nodes[cur_id], 'hops': depth, 'via_relation': via_rel})
            if depth >= max_hops:
                continue
            for nxt_id, rel, direction in adj.get(cur_id, []):
                if nxt_id not in visited:
                    visited.add(nxt_id)
                    queue.append((nxt_id, depth + 1, f'{direction}:{rel}'))
        return related

    def graph_path(self, source_name: str, target_name: str, *, max_hops: int = 4) -> list[dict[str, Any]]:
        # Sample: Find shortest path between "mod_a" and "mod_c" across ontology edges.
        src = self._resolve_node(source_name)
        dst = self._resolve_node(target_name)
        if src is None or dst is None:
            return []
        if src['node_id'] == dst['node_id']:
            return [{'node': src['canonical_name'], 'relation': None}]
        nodes, adj = self._adjacency()
        visited = {src['node_id']}
        queue: deque[tuple[str, list[dict[str, Any]]]] = deque(
            [(src['node_id'], [{'node': src['canonical_name'], 'relation': None}])]
        )
        while queue:
            cur_id, path = queue.popleft()
            if len(path) - 1 >= max_hops:
                continue
            for nxt_id, rel, direction in adj.get(cur_id, []):
                if nxt_id in visited:
                    continue
                next_step = {'node': nodes[nxt_id]['canonical_name'], 'relation': f'{direction}:{rel}'}
                new_path = [*path, next_step]
                if nxt_id == dst['node_id']:
                    return new_path
                visited.add(nxt_id)
                queue.append((nxt_id, new_path))
        return []

    def graph_hubs(self, *, limit: int = 10) -> list[dict[str, Any]]:
        # Sample: Rank ontology nodes by edge degree and return top 10 hubs.
        nodes, adj = self._adjacency()
        ranked = [
            {**node, 'degree': len(adj.get(nid, []))}
            for nid, node in nodes.items()
        ]
        ranked.sort(key=lambda item: (-item['degree'], item['canonical_name']))
        return ranked[:limit]

    def verify_node(self, canonical_name: str) -> dict[str, Any] | None:
        # Sample: Promote draft node "orders" to status "verified".
        node = self._resolve_node(canonical_name)
        if node is None:
            return None
        return self.store.set_ontology_node_status(node['node_id'], 'verified')

    def evaluate_ontology(
        self,
        cases: Sequence[dict[str, Any]],
        *,
        status: str | None = None,
        k: int = 5,
    ) -> dict[str, Any]:
        # Sample: Run 3 eval queries against draft ontology. Return recall@5 and per-case results.
        if not cases:
            return {'cases': 0, 'hits': 0, 'recall': 1.0, 'details': []}
        hits = 0
        details: list[dict[str, Any]] = []
        for case in cases:
            query = str(case['query'])
            expected = {str(x).lower() for x in case.get('expected', [])}
            found = self.lookup(query, status=status, limit=k)
            found_names = {n['canonical_name'].lower() for n in found}
            matched = bool(expected & found_names)
            if matched:
                hits += 1
            details.append({'query': query, 'expected': sorted(expected), 'found': sorted(found_names), 'hit': matched})
        return {
            'cases': len(cases),
            'hits': hits,
            'recall': round(hits / len(cases), 4),
            'details': details,
        }

    def promote_if_passing(
        self,
        cases: Sequence[dict[str, Any]],
        *,
        min_recall: float = 0.8,
    ) -> dict[str, Any]:
        # Sample: Evaluate draft ontology against benchmark cases; promote draft nodes to verified if recall >= 0.8.
        report = self.evaluate_ontology(cases)
        promoted: list[str] = []
        if float(report['recall']) >= min_recall:
            for node in self.store.list_ontology_nodes(namespace=self.namespace, status='draft'):
                updated = self.store.set_ontology_node_status(node['node_id'], 'verified')
                if updated is not None:
                    promoted.append(updated['canonical_name'])
        return {'passed': float(report['recall']) >= min_recall, 'report': report, 'promoted': promoted}
