import json
import re
from hashlib import sha256
from pathlib import Path
from typing import Any

from .sanitizer import redact_secrets
from .stores.sqlite import SqliteContextStore

_FRONTMATTER_RE = re.compile(r'^---\r?\n(.*?)\r?\n---\r?\n(.*)$', re.DOTALL)
_WIKILINK_RE = re.compile(r'\[\[([^\]|]+)(?:\|[^\]]+)?\]\]')


def _slug(text: str) -> str:
    return re.sub(r'[^A-Za-z0-9._-]+', '_', text).strip('_') or 'item'


def _sha256_text(text: str) -> str:
    return sha256(text.encode('utf-8')).hexdigest()


def _parse_markdown(text: str) -> tuple[dict[str, Any], str]:
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return {}, text.strip()
    raw_yaml, body = match.group(1), match.group(2).strip()
    meta: dict[str, Any] = {}
    for line in raw_yaml.splitlines():
        if ':' not in line:
            continue
        key, raw_val = line.split(':', 1)
        k = key.strip()
        val = raw_val.strip()
        if val.startswith('[') and val.endswith(']'):
            try:
                meta[k] = json.loads(val)
                continue
            except ValueError:
                pass
        if val in ('true', 'True'):
            meta[k] = True
        elif val in ('false', 'False'):
            meta[k] = False
        else:
            meta[k] = val.strip('"').strip("'")
    return meta, body


def _render_markdown(meta: dict[str, Any], body: str) -> str:
    lines = ['---']
    for k, v in meta.items():
        if isinstance(v, bool):
            lines.append(f'{k}: {"true" if v else "false"}')
        elif isinstance(v, list):
            lines.append(f'{k}: {json.dumps(v, ensure_ascii=True)}')
        else:
            lines.append(f'{k}: {json.dumps(str(v), ensure_ascii=True)}')
    lines.append('---')
    lines.append('')
    lines.append(body.rstrip())
    lines.append('')
    return '\n'.join(lines)


class ObsidianVaultSync:
    def __init__(self, store: SqliteContextStore, vault_dir: str | Path) -> None:
        # Sample: Bind ObsidianVaultSync to store and local vault folder V-1.
        self.store = store
        self.vault_dir = Path(vault_dir)

    def export_vault(self) -> dict[str, int]:
        # Sample: Export active memories and ontology nodes to Markdown files with [[wikilinks]] without overwriting human edits.
        mem_dir = self.vault_dir / 'Memories'
        ont_dir = self.vault_dir / 'Ontology'
        mem_dir.mkdir(parents=True, exist_ok=True)
        ont_dir.mkdir(parents=True, exist_ok=True)

        written = 0
        skipped_human = 0

        for mem in self.store.list_memory_items(status='active', limit=500):
            rel = mem.get('external_md_path') or f"Memories/{_slug(mem['kind'])}_{mem['memory_id'][:8]}.md"
            target = self.vault_dir / rel
            if target.exists():
                disk_sha = _sha256_text(target.read_text(encoding='utf-8'))
                if mem.get('human_locked') or (
                    mem.get('external_md_sha256') and disk_sha != mem['external_md_sha256']
                ):
                    skipped_human += 1
                    continue
            safe_content = str(redact_secrets(mem['content']))
            meta = {
                'id': mem['memory_id'],
                'type': 'memory',
                'kind': mem['kind'],
                'source_conversation': mem['source_conversation'],
                'topic_tags': mem['topic_tags'],
                'authority_source': mem['authority_source'],
                'human_locked': bool(mem['human_locked']),
            }
            rendered = _render_markdown(meta, safe_content)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(rendered, encoding='utf-8')
            new_sha = _sha256_text(rendered)
            with self.store._lock:
                self.store._conn.execute(
                    'UPDATE memory_items SET external_md_path = ?, external_md_sha256 = ? WHERE memory_id = ?',
                    (rel, new_sha, mem['memory_id']),
                )
                self.store._conn.commit()
            written += 1

        nodes = self.store.list_ontology_nodes()
        by_id = {n['node_id']: n for n in nodes}
        edges = self.store.list_ontology_edges()
        out_links: dict[str, list[str]] = {}
        for edge in edges:
            if edge['status'] == 'deprecated':
                continue
            dst = by_id.get(edge['to_node_id'])
            if dst is not None:
                out_links.setdefault(edge['from_node_id'], []).append(
                    f"- {edge['relation']} [[{dst['canonical_name']}]]"
                )

        for node in nodes:
            if node['status'] == 'deprecated':
                continue
            rel = node.get('external_md_path') or f"Ontology/{_slug(node['canonical_name'])}.md"
            target = self.vault_dir / rel
            if target.exists():
                disk_sha = _sha256_text(target.read_text(encoding='utf-8'))
                if node.get('human_locked') or (
                    node.get('external_md_sha256') and disk_sha != node['external_md_sha256']
                ):
                    skipped_human += 1
                    continue
            links_block = '\n'.join(sorted(set(out_links.get(node['node_id'], []))))
            body_parts = [f"# {node['canonical_name']}", '', str(redact_secrets(node['definition']))]
            if node.get('expression'):
                body_parts.extend(['', '```sql', str(redact_secrets(node['expression'])), '```'])
            if links_block:
                body_parts.extend(['', '## Relations', links_block])
            meta = {
                'id': node['node_id'],
                'type': 'ontology',
                'node_type': node['node_type'],
                'canonical_name': node['canonical_name'],
                'aliases': node['aliases'],
                'status': node['status'],
                'authority_source': node['authority_source'],
                'human_locked': bool(node['human_locked']),
            }
            rendered = _render_markdown(meta, '\n'.join(body_parts))
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(rendered, encoding='utf-8')
            new_sha = _sha256_text(rendered)
            with self.store._lock:
                self.store._conn.execute(
                    'UPDATE ontology_nodes SET external_md_path = ?, external_md_sha256 = ? WHERE node_id = ?',
                    (rel, new_sha, node['node_id']),
                )
                self.store._conn.commit()
            written += 1

        return {'written': written, 'skippedHuman': skipped_human}

    def import_vault(self) -> dict[str, int]:
        # Sample: Import human-edited Markdown notes from Obsidian vault and lock them as authority_source="human".
        imported = 0
        mem_dir = self.vault_dir / 'Memories'
        if mem_dir.is_dir():
            for path in sorted(mem_dir.rglob('*.md')):
                rel = path.relative_to(self.vault_dir).as_posix()
                raw = path.read_text(encoding='utf-8')
                sha = _sha256_text(raw)
                meta, body = _parse_markdown(raw)
                clean_body = str(redact_secrets(body))
                existing = self.store._conn.execute(
                    'SELECT memory_id, external_md_sha256 FROM memory_items WHERE external_md_path = ?',
                    (rel,),
                ).fetchone()
                if existing is not None and existing['external_md_sha256'] == sha:
                    continue
                if existing is not None:
                    with self.store._lock:
                        self.store._conn.execute(
                            "UPDATE memory_items SET content = ?, authority_source = 'human', "
                            'human_locked = 1, external_md_sha256 = ? WHERE memory_id = ?',
                            (clean_body, sha, existing['memory_id']),
                        )
                        self.store._conn.commit()
                else:
                    self.store.insert_memory_item(
                        {
                            'memory_id': meta.get('id'),
                            'source_conversation': str(meta.get('source_conversation', 'obsidian')),
                            'kind': str(meta.get('kind', 'fact')),
                            'topic_tags': list(meta.get('topic_tags', [])),
                            'content': clean_body,
                            'authority_source': 'human',
                            'human_locked': True,
                            'external_md_path': rel,
                            'external_md_sha256': sha,
                        }
                    )
                imported += 1

        ont_dir = self.vault_dir / 'Ontology'
        if ont_dir.is_dir():
            for path in sorted(ont_dir.rglob('*.md')):
                rel = path.relative_to(self.vault_dir).as_posix()
                raw = path.read_text(encoding='utf-8')
                sha = _sha256_text(raw)
                meta, body = _parse_markdown(raw)
                existing_row = self.store._conn.execute(
                    'SELECT node_id, external_md_sha256 FROM ontology_nodes WHERE external_md_path = ?',
                    (rel,),
                ).fetchone()
                if existing_row is not None and existing_row['external_md_sha256'] == sha:
                    continue
                canonical = str(meta.get('canonical_name') or path.stem)
                lines = [ln for ln in body.splitlines() if not ln.startswith('# ') and not ln.startswith('## ')]
                definition = str(redact_secrets('\n'.join(ln for ln in lines if not ln.startswith('- ')).strip() or canonical))
                node, _ = self.store.upsert_ontology_node(
                    {
                        'node_type': str(meta.get('node_type', 'entity')),
                        'canonical_name': canonical,
                        'aliases': list(meta.get('aliases', [])),
                        'definition': definition,
                        'source_kind': 'human',
                        'status': 'verified',
                        'authority_source': 'human',
                        'human_locked': True,
                        'external_md_path': rel,
                        'external_md_sha256': sha,
                        'confidence': 1.0,
                    }
                )
                for linked_name in _WIKILINK_RE.findall(body):
                    if linked_name.lower() == canonical.lower():
                        continue
                    target, _ = self.store.upsert_ontology_node(
                        {
                            'node_type': 'entity',
                            'canonical_name': linked_name,
                            'definition': f'Referenced from {canonical}',
                            'source_kind': 'human',
                            'status': 'draft',
                        }
                    )
                    self.store.upsert_ontology_edge(
                        {
                            'from_node_id': node['node_id'],
                            'to_node_id': target['node_id'],
                            'relation': 'links_to',
                            'status': 'verified',
                        }
                    )
                imported += 1
        return {'imported': imported}

    def sync_vault(self) -> dict[str, int]:
        # Sample: Run import_vault first so human edits win, then export_vault for new agent items.
        imp = self.import_vault()
        exp = self.export_vault()
        return {**imp, **exp}
