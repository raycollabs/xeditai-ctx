import json
import re
import sqlite3
import threading
import time
import uuid
from hashlib import sha256
from typing import Any

from ..compaction import estimate_tokens
from ..sanitizer import redact_secrets


def _digest_text(text: str) -> str:
    return sha256(text.encode('utf-8')).hexdigest()


def _query_terms(query: str) -> list[str]:
    return list(dict.fromkeys(re.findall(r'[a-z0-9_]+', query.lower())))[:12]


class SqliteContextStore:
    def __init__(self, db_path: str | None = None, *, redact_on_write: bool = False) -> None:
        # Sample: Open an in-memory SQLite store. Create turns, summaries, actions, and jobs tables.
        self.db_path = db_path or ':memory:'
        self.redact_on_write = redact_on_write
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS turns (
                    turn_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    turn_number INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    text TEXT NOT NULL,
                    token_count INTEGER NOT NULL,
                    path TEXT,
                    goal_id TEXT,
                    digest TEXT NOT NULL,
                    UNIQUE (conversation_id, turn_number)
                );
                CREATE TABLE IF NOT EXISTS summaries (
                    summary_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    revision INTEGER NOT NULL,
                    covered_turn INTEGER NOT NULL,
                    summary_json TEXT NOT NULL,
                    digest TEXT NOT NULL,
                    UNIQUE (conversation_id, revision)
                );
                CREATE TABLE IF NOT EXISTS summary_nodes (
                    conversation_id TEXT NOT NULL,
                    level INTEGER NOT NULL,
                    first_turn INTEGER NOT NULL,
                    last_turn INTEGER NOT NULL,
                    body_json TEXT NOT NULL,
                    token_count INTEGER NOT NULL DEFAULT 0,
                    digest TEXT NOT NULL,
                    PRIMARY KEY (conversation_id, level, first_turn, last_turn)
                );
                CREATE TABLE IF NOT EXISTS conversations (
                    conversation_id TEXT PRIMARY KEY,
                    current_stage TEXT NOT NULL DEFAULT 'design',
                    predicted_next_stage TEXT,
                    stage_confidence REAL NOT NULL DEFAULT 0.0,
                    updated_at REAL NOT NULL DEFAULT 0.0
                );
                CREATE TABLE IF NOT EXISTS action_summaries (
                    action_id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    turn_start INTEGER NOT NULL,
                    turn_end INTEGER NOT NULL,
                    stage TEXT NOT NULL,
                    predicted_next_stage TEXT NOT NULL,
                    action_summary TEXT NOT NULL,
                    predicted_next_prompts_json TEXT NOT NULL,
                    active_refs_json TEXT NOT NULL,
                    head_revision INTEGER NOT NULL DEFAULT 0,
                    prewarmed_bundle_json TEXT,
                    matched_count INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS background_jobs (
                    job_id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    job_kind TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    state TEXT NOT NULL DEFAULT 'pending',
                    attempts INTEGER NOT NULL DEFAULT 0,
                    due_at REAL NOT NULL,
                    lease_until REAL,
                    worker_id TEXT,
                    last_error TEXT,
                    created_at REAL NOT NULL,
                    finished_at REAL
                );
                CREATE TABLE IF NOT EXISTS memory_items (
                    memory_id TEXT PRIMARY KEY,
                    source_conversation TEXT NOT NULL,
                    source_turns_json TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    topic_tags_json TEXT NOT NULL,
                    content TEXT NOT NULL,
                    refs_json TEXT NOT NULL,
                    utility_score REAL NOT NULL DEFAULT 1.0,
                    recall_count INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'active',
                    superseded_by TEXT,
                    authority_source TEXT NOT NULL DEFAULT 'agent',
                    human_locked INTEGER NOT NULL DEFAULT 0,
                    external_md_path TEXT,
                    external_md_sha256 TEXT,
                    digest TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    last_recalled_at REAL
                );
                CREATE TABLE IF NOT EXISTS ontology_nodes (
                    node_id TEXT PRIMARY KEY,
                    namespace TEXT NOT NULL DEFAULT 'default',
                    node_type TEXT NOT NULL,
                    canonical_name TEXT NOT NULL,
                    aliases_json TEXT NOT NULL,
                    definition TEXT NOT NULL,
                    expression TEXT,
                    source_kind TEXT NOT NULL DEFAULT 'conversation',
                    physical_refs_json TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'draft',
                    authority_source TEXT NOT NULL DEFAULT 'agent',
                    human_locked INTEGER NOT NULL DEFAULT 0,
                    external_md_path TEXT,
                    external_md_sha256 TEXT,
                    confidence REAL NOT NULL DEFAULT 0.5,
                    updated_at REAL NOT NULL,
                    UNIQUE (namespace, node_type, canonical_name)
                );
                CREATE TABLE IF NOT EXISTS ontology_edges (
                    edge_id TEXT PRIMARY KEY,
                    from_node_id TEXT NOT NULL,
                    to_node_id TEXT NOT NULL,
                    relation TEXT NOT NULL,
                    weight REAL NOT NULL DEFAULT 1.0,
                    evidence_json TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'draft',
                    UNIQUE (from_node_id, to_node_id, relation)
                );
                CREATE TABLE IF NOT EXISTS ontology_conflicts (
                    conflict_id TEXT PRIMARY KEY,
                    namespace TEXT NOT NULL DEFAULT 'default',
                    candidate_name TEXT NOT NULL,
                    source_a_ref_json TEXT NOT NULL,
                    source_b_ref_json TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    state TEXT NOT NULL DEFAULT 'open',
                    resolved_node_id TEXT,
                    created_at REAL NOT NULL,
                    resolved_at REAL
                );
                CREATE TABLE IF NOT EXISTS architecture_opinions (
                    opinion_id TEXT PRIMARY KEY,
                    topic TEXT NOT NULL,
                    applicable_stages_json TEXT NOT NULL,
                    title TEXT NOT NULL,
                    guidance TEXT NOT NULL,
                    anti_patterns TEXT,
                    authority TEXT NOT NULL DEFAULT 'advisory',
                    authority_source TEXT NOT NULL DEFAULT 'human',
                    created_at REAL NOT NULL,
                    UNIQUE (topic, title)
                );
                """
            )
            cols = {row['name'] for row in self._conn.execute('PRAGMA table_info(turns)').fetchall()}
            if 'goal_id' not in cols:
                self._conn.execute('ALTER TABLE turns ADD COLUMN goal_id TEXT')
            self._conn.commit()

    def append_turn(
        self,
        conversation_id: str,
        role: str,
        text: str,
        *,
        path: str | None = None,
        goal_id: str | None = None,
        token_count: int | None = None,
    ) -> dict:
        # Sample: Append user turn "hello" to C-1 with goal reqA. Return turn_number 1 with sha256 digest.
        stored_text = str(redact_secrets(text)) if self.redact_on_write else text
        count = token_count if token_count is not None else estimate_tokens(stored_text)
        digest = _digest_text(stored_text)
        with self._lock:
            row = self._conn.execute(
                'SELECT COALESCE(MAX(turn_number), 0) AS latest FROM turns WHERE conversation_id = ?',
                (conversation_id,),
            ).fetchone()
            turn_number = int(row['latest']) + 1
            cur = self._conn.execute(
                'INSERT INTO turns (conversation_id, turn_number, role, text, token_count, path, goal_id, digest) '
                'VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
                (conversation_id, turn_number, role, stored_text, count, path, goal_id, digest),
            )
            self._conn.commit()
            return {
                'turn_id': cur.lastrowid,
                'conversation_id': conversation_id,
                'turn_number': turn_number,
                'role': role,
                'text': stored_text,
                'token_count': count,
                'path': path,
                'goal_id': goal_id,
                'digest': digest,
            }

    def get_turns(
        self,
        conversation_id: str,
        *,
        after_turn: int = 0,
        goal_id: str | None = None,
    ) -> list[dict]:
        # Sample: Append turns for reqA, reqB, reqC, reqA. Request goal_id reqA. Return only reqA turns.
        with self._lock:
            if goal_id is None:
                rows = self._conn.execute(
                    'SELECT turn_id, conversation_id, turn_number, role, text, token_count, path, goal_id, digest '
                    'FROM turns WHERE conversation_id = ? AND turn_number > ? ORDER BY turn_number ASC',
                    (conversation_id, after_turn),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    'SELECT turn_id, conversation_id, turn_number, role, text, token_count, path, goal_id, digest '
                    'FROM turns WHERE conversation_id = ? AND turn_number > ? AND goal_id = ? ORDER BY turn_number ASC',
                    (conversation_id, after_turn, goal_id),
                ).fetchall()
            return [dict(row) for row in rows]

    def total_tokens(self, conversation_id: str, *, after_turn: int = 0) -> int:
        # Sample: Sum token_count for turns after covered_turn in C-1. Return integer total.
        with self._lock:
            row = self._conn.execute(
                'SELECT COALESCE(SUM(token_count), 0) AS total '
                'FROM turns WHERE conversation_id = ? AND turn_number > ?',
                (conversation_id, after_turn),
            ).fetchone()
            return int(row['total'])

    def latest_summary(self, conversation_id: str) -> dict | None:
        # Sample: Read latest summary for C-1 before compaction. Return None.
        with self._lock:
            row = self._conn.execute(
                'SELECT revision, covered_turn, summary_json, digest '
                'FROM summaries WHERE conversation_id = ? ORDER BY revision DESC LIMIT 1',
                (conversation_id,),
            ).fetchone()
            if row is None:
                return None
            return {
                'revision': int(row['revision']),
                'coveredTurn': int(row['covered_turn']),
                'summary': json.loads(row['summary_json']),
                'digest': row['digest'],
            }

    def save_summary(self, conversation_id: str, covered_turn: int, summary: dict) -> dict:
        # Sample: Save summary covering turns 1 to 4 for C-1. Return revision 1 and its digest.
        with self._lock:
            current = self.latest_summary(conversation_id)
            revision = (current['revision'] + 1) if current is not None else 1
            cleaned = redact_secrets(summary) if self.redact_on_write else summary
            payload = json.dumps(cleaned, sort_keys=True, ensure_ascii=True)
            digest = _digest_text(payload)
            self._conn.execute(
                'INSERT INTO summaries (conversation_id, revision, covered_turn, summary_json, digest) '
                'VALUES (?, ?, ?, ?, ?)',
                (conversation_id, revision, covered_turn, payload, digest),
            )
            self._conn.commit()
            return {
                'revision': revision,
                'coveredTurn': covered_turn,
                'summary': cleaned,
                'digest': digest,
            }

    def save_node(
        self,
        conversation_id: str,
        level: int,
        first_turn: int,
        last_turn: int,
        body: dict,
        token_count: int = 0,
    ) -> dict:
        # Sample: Save level-0 tree node for turns 1 to 4 in C-1. Return node dict with digest.
        cleaned = redact_secrets(body) if self.redact_on_write else body
        payload = json.dumps(cleaned, sort_keys=True, ensure_ascii=True)
        digest = _digest_text(payload)
        with self._lock:
            self._conn.execute(
                'INSERT OR IGNORE INTO summary_nodes '
                '(conversation_id, level, first_turn, last_turn, body_json, token_count, digest) '
                'VALUES (?, ?, ?, ?, ?, ?, ?)',
                (conversation_id, level, first_turn, last_turn, payload, token_count, digest),
            )
            self._conn.commit()
        return {
            'conversation_id': conversation_id,
            'level': level,
            'first': first_turn,
            'last': last_turn,
            'body': cleaned,
            'token_count': token_count,
            'digest': digest,
        }

    def list_nodes(self, conversation_id: str) -> list[dict]:
        # Sample: List summary_nodes for C-1 ordered by first turn and descending level.
        with self._lock:
            rows = self._conn.execute(
                'SELECT conversation_id, level, first_turn, last_turn, body_json, token_count, digest '
                'FROM summary_nodes WHERE conversation_id = ? ORDER BY first_turn ASC, level DESC',
                (conversation_id,),
            ).fetchall()
            return [
                {
                    'conversation_id': row['conversation_id'],
                    'level': int(row['level']),
                    'first': int(row['first_turn']),
                    'last': int(row['last_turn']),
                    'body': json.loads(row['body_json']),
                    'token_count': int(row['token_count']),
                    'digest': row['digest'],
                }
                for row in rows
            ]

    def search_turns(
        self,
        query: str,
        *,
        conversation_id: str | None = None,
        limit: int = 10,
    ) -> list[dict]:
        # Sample: Search "jwt refresh" across all conversations. Return matching turns ordered by match score.
        terms = _query_terms(query)
        if not terms or limit <= 0:
            return []
        with self._lock:
            if conversation_id is None:
                rows = self._conn.execute(
                    'SELECT turn_id, conversation_id, turn_number, role, text, token_count, path, goal_id, digest '
                    'FROM turns ORDER BY turn_id DESC'
                ).fetchall()
            else:
                rows = self._conn.execute(
                    'SELECT turn_id, conversation_id, turn_number, role, text, token_count, path, goal_id, digest '
                    'FROM turns WHERE conversation_id = ? ORDER BY turn_number DESC',
                    (conversation_id,),
                ).fetchall()
        scored = []
        for row in rows:
            lowered = str(row['text']).lower()
            hits = sum(term in lowered for term in terms)
            if hits > 0:
                item = dict(row)
                item['match_count'] = hits
                scored.append((-hits, -int(row['turn_id']), item))
        scored.sort(key=lambda entry: (entry[0], entry[1]))
        return [entry[2] for entry in scored[:limit]]

    def upsert_conversation_stage(
        self,
        conversation_id: str,
        current_stage: str,
        predicted_next_stage: str,
        confidence: float,
    ) -> dict[str, Any]:
        # Sample: Save stage "coding" and predicted next "testing" for C-1. Return stored row dict.
        now = time.time()
        with self._lock:
            self._conn.execute(
                'INSERT INTO conversations (conversation_id, current_stage, predicted_next_stage, stage_confidence, updated_at) '
                'VALUES (?, ?, ?, ?, ?) '
                'ON CONFLICT(conversation_id) DO UPDATE SET '
                'current_stage = excluded.current_stage, '
                'predicted_next_stage = excluded.predicted_next_stage, '
                'stage_confidence = excluded.stage_confidence, '
                'updated_at = excluded.updated_at',
                (conversation_id, current_stage, predicted_next_stage, confidence, now),
            )
            self._conn.commit()
        return {
            'conversation_id': conversation_id,
            'current_stage': current_stage,
            'predicted_next_stage': predicted_next_stage,
            'stage_confidence': confidence,
            'updated_at': now,
        }

    def get_conversation_stage(self, conversation_id: str) -> dict[str, Any] | None:
        # Sample: Read stage metadata for C-1. Return None if C-1 has no stage row.
        with self._lock:
            row = self._conn.execute(
                'SELECT conversation_id, current_stage, predicted_next_stage, stage_confidence, updated_at '
                'FROM conversations WHERE conversation_id = ?',
                (conversation_id,),
            ).fetchone()
            return dict(row) if row is not None else None

    def insert_action_summary(self, record: dict[str, Any]) -> dict[str, Any]:
        # Sample: Store summarized action for turns 1 to 4 of C-1. Return saved record with action_id.
        action_id = str(record.get('action_id') or uuid.uuid4())
        now = float(record.get('created_at') or time.time())
        cleaned = redact_secrets(record) if self.redact_on_write else dict(record)
        prompts = list(cleaned.get('predicted_next_prompts', []))
        refs = list(cleaned.get('active_refs', []))
        bundle = cleaned.get('prewarmed_bundle')
        with self._lock:
            self._conn.execute(
                'INSERT INTO action_summaries '
                '(action_id, conversation_id, turn_start, turn_end, stage, predicted_next_stage, '
                'action_summary, predicted_next_prompts_json, active_refs_json, head_revision, '
                'prewarmed_bundle_json, matched_count, created_at) '
                'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
                (
                    action_id,
                    cleaned['conversation_id'],
                    int(cleaned['turn_start']),
                    int(cleaned['turn_end']),
                    cleaned['stage'],
                    cleaned['predicted_next_stage'],
                    cleaned['action_summary'],
                    json.dumps(prompts, ensure_ascii=True),
                    json.dumps(refs, ensure_ascii=True),
                    int(cleaned.get('head_revision', 0)),
                    json.dumps(bundle, ensure_ascii=True) if bundle is not None else None,
                    int(cleaned.get('matched_count', 0)),
                    now,
                ),
            )
            self._conn.commit()
        return {
            'action_id': action_id,
            'conversation_id': cleaned['conversation_id'],
            'turn_start': int(cleaned['turn_start']),
            'turn_end': int(cleaned['turn_end']),
            'stage': cleaned['stage'],
            'predicted_next_stage': cleaned['predicted_next_stage'],
            'action_summary': cleaned['action_summary'],
            'predicted_next_prompts': prompts,
            'active_refs': refs,
            'head_revision': int(cleaned.get('head_revision', 0)),
            'prewarmed_bundle': bundle,
            'matched_count': int(cleaned.get('matched_count', 0)),
            'created_at': now,
        }

    def list_action_summaries(self, conversation_id: str, limit: int = 20) -> list[dict[str, Any]]:
        # Sample: List recent action summaries for C-1 ordered newest first.
        with self._lock:
            rows = self._conn.execute(
                'SELECT action_id, conversation_id, turn_start, turn_end, stage, predicted_next_stage, '
                'action_summary, predicted_next_prompts_json, active_refs_json, head_revision, '
                'prewarmed_bundle_json, matched_count, created_at '
                'FROM action_summaries WHERE conversation_id = ? '
                'ORDER BY turn_end DESC, created_at DESC LIMIT ?',
                (conversation_id, limit),
            ).fetchall()
            return [
                {
                    'action_id': row['action_id'],
                    'conversation_id': row['conversation_id'],
                    'turn_start': int(row['turn_start']),
                    'turn_end': int(row['turn_end']),
                    'stage': row['stage'],
                    'predicted_next_stage': row['predicted_next_stage'],
                    'action_summary': row['action_summary'],
                    'predicted_next_prompts': json.loads(row['predicted_next_prompts_json']),
                    'active_refs': json.loads(row['active_refs_json']),
                    'head_revision': int(row['head_revision']),
                    'prewarmed_bundle': (
                        json.loads(row['prewarmed_bundle_json'])
                        if row['prewarmed_bundle_json'] is not None
                        else None
                    ),
                    'matched_count': int(row['matched_count']),
                    'created_at': float(row['created_at']),
                }
                for row in rows
            ]

    def increment_action_match(self, action_id: str) -> None:
        # Sample: Increment matched_count on action_id A-1 after a fast-path prompt hit.
        with self._lock:
            self._conn.execute(
                'UPDATE action_summaries SET matched_count = matched_count + 1 WHERE action_id = ?',
                (action_id,),
            )
            self._conn.commit()

    def enqueue_job(
        self,
        conversation_id: str,
        job_kind: str,
        payload: dict[str, Any] | None = None,
        *,
        due_at: float | None = None,
    ) -> str:
        # Sample: Enqueue background job "curate_turn" for C-1. Return UUID job_id.
        job_id = str(uuid.uuid4())
        now = time.time()
        due = now if due_at is None else due_at
        with self._lock:
            self._conn.execute(
                'INSERT INTO background_jobs '
                '(job_id, conversation_id, job_kind, payload_json, state, attempts, due_at, created_at) '
                "VALUES (?, ?, ?, ?, 'pending', 0, ?, ?)",
                (job_id, conversation_id, job_kind, json.dumps(payload or {}, ensure_ascii=True), due, now),
            )
            self._conn.commit()
        return job_id

    def claim_job(
        self,
        worker_id: str,
        *,
        lease_seconds: float = 30.0,
        now: float | None = None,
    ) -> dict[str, Any] | None:
        # Sample: Claim due pending or expired-lease job as worker W-1. Return claimed job or None.
        ts = time.time() if now is None else now
        lease_until = ts + lease_seconds
        with self._lock:
            row = self._conn.execute(
                'SELECT job_id, conversation_id, job_kind, payload_json, state, attempts, due_at '
                'FROM background_jobs '
                "WHERE ((state = 'pending' AND due_at <= ?) OR (state = 'running' AND lease_until <= ?)) "
                'ORDER BY due_at ASC, created_at ASC LIMIT 1',
                (ts, ts),
            ).fetchone()
            if row is None:
                return None
            updated = self._conn.execute(
                'UPDATE background_jobs '
                "SET state = 'running', attempts = attempts + 1, worker_id = ?, lease_until = ? "
                "WHERE job_id = ? AND state = ? AND (lease_until IS NULL OR lease_until <= ?)",
                (worker_id, lease_until, row['job_id'], row['state'], ts),
            )
            self._conn.commit()
            if updated.rowcount != 1:
                return None
            return {
                'job_id': row['job_id'],
                'conversation_id': row['conversation_id'],
                'job_kind': row['job_kind'],
                'payload': json.loads(row['payload_json']),
                'attempts': int(row['attempts']) + 1,
                'worker_id': worker_id,
                'lease_until': lease_until,
            }

    def heartbeat_job(
        self,
        job_id: str,
        worker_id: str,
        *,
        lease_seconds: float = 30.0,
        now: float | None = None,
    ) -> bool:
        # Sample: Extend lease for running job J-1 owned by W-1. Return False if another worker took over.
        ts = time.time() if now is None else now
        with self._lock:
            cur = self._conn.execute(
                'UPDATE background_jobs SET lease_until = ? '
                "WHERE job_id = ? AND worker_id = ? AND state = 'running'",
                (ts + lease_seconds, job_id, worker_id),
            )
            self._conn.commit()
            return cur.rowcount == 1

    def finish_job(self, job_id: str, worker_id: str, *, now: float | None = None) -> bool:
        # Sample: Mark job J-1 succeeded for worker W-1. Return True if lease still owned by W-1.
        ts = time.time() if now is None else now
        with self._lock:
            cur = self._conn.execute(
                "UPDATE background_jobs SET state = 'succeeded', lease_until = NULL, finished_at = ? "
                "WHERE job_id = ? AND worker_id = ? AND state = 'running'",
                (ts, job_id, worker_id),
            )
            self._conn.commit()
            return cur.rowcount == 1

    def fail_job(
        self,
        job_id: str,
        worker_id: str,
        error: str,
        *,
        max_attempts: int = 3,
        retry_delay: float = 0.05,
        now: float | None = None,
    ) -> str:
        # Sample: Fail job J-1 at attempt 1 under max_attempts 3. Requeue pending. At attempt 3 mark dead.
        ts = time.time() if now is None else now
        with self._lock:
            row = self._conn.execute(
                "SELECT attempts FROM background_jobs WHERE job_id = ? AND worker_id = ? AND state = 'running'",
                (job_id, worker_id),
            ).fetchone()
            if row is None:
                return 'stale'
            attempts = int(row['attempts'])
            if attempts >= max_attempts:
                self._conn.execute(
                    "UPDATE background_jobs SET state = 'dead', lease_until = NULL, last_error = ?, finished_at = ? "
                    'WHERE job_id = ?',
                    (error[:500], ts, job_id),
                )
                self._conn.commit()
                return 'dead'
            self._conn.execute(
                "UPDATE background_jobs SET state = 'pending', lease_until = NULL, due_at = ?, last_error = ? "
                'WHERE job_id = ?',
                (ts + retry_delay, error[:500], job_id),
            )
            self._conn.commit()
            return 'pending'

    def insert_memory_item(self, item: dict[str, Any]) -> dict[str, Any]:
        # Sample: Insert active memory item for C-1. Return stored memory dict with memory_id and digest.
        now = float(item.get('created_at') or time.time())
        cleaned = redact_secrets(item) if self.redact_on_write else dict(item)
        content = str(cleaned['content'])
        digest = _digest_text(content)
        memory_id = str(cleaned.get('memory_id') or uuid.uuid4())
        turns = list(cleaned.get('source_turns', []))
        tags = list(cleaned.get('topic_tags', []))
        refs = list(cleaned.get('refs', []))
        with self._lock:
            existing = self._conn.execute(
                "SELECT memory_id, source_conversation, source_turns_json, kind, topic_tags_json, "
                "content, refs_json, utility_score, recall_count, status, superseded_by, "
                "authority_source, human_locked, external_md_path, external_md_sha256, digest, created_at, last_recalled_at "
                "FROM memory_items WHERE source_conversation = ? AND digest = ? AND status = 'active'",
                (cleaned['source_conversation'], digest),
            ).fetchone()
            if existing is not None:
                return self._memory_row_to_dict(existing)
            self._conn.execute(
                'INSERT INTO memory_items '
                '(memory_id, source_conversation, source_turns_json, kind, topic_tags_json, content, refs_json, '
                'utility_score, recall_count, status, superseded_by, authority_source, human_locked, '
                'external_md_path, external_md_sha256, digest, created_at, last_recalled_at) '
                'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
                (
                    memory_id,
                    cleaned['source_conversation'],
                    json.dumps(turns, ensure_ascii=True),
                    cleaned.get('kind', 'fact'),
                    json.dumps(tags, ensure_ascii=True),
                    content,
                    json.dumps(refs, ensure_ascii=True),
                    float(cleaned.get('utility_score', 1.0)),
                    int(cleaned.get('recall_count', 0)),
                    cleaned.get('status', 'active'),
                    cleaned.get('superseded_by'),
                    cleaned.get('authority_source', 'agent'),
                    1 if cleaned.get('human_locked') else 0,
                    cleaned.get('external_md_path'),
                    cleaned.get('external_md_sha256'),
                    digest,
                    now,
                    cleaned.get('last_recalled_at'),
                ),
            )
            self._conn.commit()
            row = self._conn.execute('SELECT * FROM memory_items WHERE memory_id = ?', (memory_id,)).fetchone()
            return self._memory_row_to_dict(row)

    def _memory_row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            'memory_id': row['memory_id'],
            'source_conversation': row['source_conversation'],
            'source_turns': json.loads(row['source_turns_json']),
            'kind': row['kind'],
            'topic_tags': json.loads(row['topic_tags_json']),
            'content': row['content'],
            'refs': json.loads(row['refs_json']),
            'utility_score': float(row['utility_score']),
            'recall_count': int(row['recall_count']),
            'status': row['status'],
            'superseded_by': row['superseded_by'],
            'authority_source': row['authority_source'],
            'human_locked': bool(row['human_locked']),
            'external_md_path': row['external_md_path'],
            'external_md_sha256': row['external_md_sha256'],
            'digest': row['digest'],
            'created_at': float(row['created_at']),
            'last_recalled_at': float(row['last_recalled_at']) if row['last_recalled_at'] is not None else None,
        }

    def list_memory_items(
        self,
        *,
        status: str | None = 'active',
        kind: str | None = None,
        exclude_conversation: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        # Sample: List active promoted memory items across conversations excluding C-1.
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            clauses.append('status = ?')
            params.append(status)
        if kind is not None:
            clauses.append('kind = ?')
            params.append(kind)
        if exclude_conversation is not None:
            clauses.append('source_conversation <> ?')
            params.append(exclude_conversation)
        where = ('WHERE ' + ' AND '.join(clauses)) if clauses else ''
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(
                f'SELECT * FROM memory_items {where} ORDER BY utility_score DESC, created_at DESC LIMIT ?',
                params,
            ).fetchall()
            return [self._memory_row_to_dict(row) for row in rows]

    def record_memory_recall(self, memory_id: str) -> None:
        # Sample: Increment recall_count and update last_recalled_at for memory M-1.
        with self._lock:
            self._conn.execute(
                'UPDATE memory_items SET recall_count = recall_count + 1, last_recalled_at = ? WHERE memory_id = ?',
                (time.time(), memory_id),
            )
            self._conn.commit()

    def supersede_memory_item(self, old_memory_id: str, new_memory_id: str, *, allow_human_override: bool = False) -> bool:
        # Sample: Mark agent memory M-1 superseded by M-2. Refuse overwriting human_locked M-1 unless allowed.
        with self._lock:
            row = self._conn.execute(
                'SELECT human_locked, authority_source FROM memory_items WHERE memory_id = ?',
                (old_memory_id,),
            ).fetchone()
            if row is None:
                return False
            if not allow_human_override and (bool(row['human_locked']) or row['authority_source'] == 'human'):
                return False
            self._conn.execute(
                "UPDATE memory_items SET status = 'superseded', superseded_by = ? WHERE memory_id = ?",
                (new_memory_id, old_memory_id),
            )
            self._conn.commit()
            return True

    def get_memory_by_vault_path(self, external_md_path: str) -> dict[str, Any] | None:
        # Sample: Look up memory item linked to "Memories/constraint_1.md". Return memory dict or None.
        with self._lock:
            row = self._conn.execute(
                'SELECT * FROM memory_items WHERE external_md_path = ?',
                (external_md_path,),
            ).fetchone()
            return self._memory_row_to_dict(row) if row is not None else None

    def set_memory_vault_ref(self, memory_id: str, external_md_path: str, external_md_sha256: str) -> None:
        # Sample: Save vault path and SHA-256 digest on memory M-1.
        with self._lock:
            self._conn.execute(
                'UPDATE memory_items SET external_md_path = ?, external_md_sha256 = ? WHERE memory_id = ?',
                (external_md_path, external_md_sha256, memory_id),
            )
            self._conn.commit()

    def update_human_memory_from_vault(self, memory_id: str, content: str, external_md_sha256: str) -> None:
        # Sample: Update memory M-1 content from Obsidian edit and set human_locked.
        stored_content = str(redact_secrets(content)) if self.redact_on_write else content
        with self._lock:
            self._conn.execute(
                "UPDATE memory_items SET content = ?, authority_source = 'human', "
                'human_locked = 1, external_md_sha256 = ? WHERE memory_id = ?',
                (stored_content, external_md_sha256, memory_id),
            )
            self._conn.commit()

    def upsert_ontology_node(self, node: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
        # Sample: Upsert ontology node "jwt_guard". Record conflict if agent attempts to overwrite human_locked node.
        cleaned = redact_secrets(node) if self.redact_on_write else dict(node)
        namespace = str(cleaned.get('namespace', 'default'))
        node_type = str(cleaned.get('node_type', 'entity'))
        canonical_name = str(cleaned['canonical_name'])
        aliases = list(dict.fromkeys(str(a) for a in cleaned.get('aliases', [])))
        definition = str(cleaned['definition'])
        expression = cleaned.get('expression')
        source_kind = str(cleaned.get('source_kind', 'conversation'))
        physical_refs = list(cleaned.get('physical_refs', []))
        status = str(cleaned.get('status', 'draft'))
        authority_source = str(cleaned.get('authority_source', 'agent'))
        human_locked = bool(cleaned.get('human_locked', False))
        confidence = float(cleaned.get('confidence', 0.5))
        now = time.time()

        with self._lock:
            existing = self._conn.execute(
                'SELECT * FROM ontology_nodes WHERE namespace = ? AND node_type = ? AND canonical_name = ?',
                (namespace, node_type, canonical_name),
            ).fetchone()
            if existing is not None:
                existing_dict = self._ontology_node_to_dict(existing)
                is_protected = existing_dict['human_locked'] or existing_dict['authority_source'] == 'human'
                differs = (
                    existing_dict['definition'] != definition
                    or (expression is not None and existing_dict['expression'] != expression)
                )
                if is_protected and authority_source != 'human' and differs:
                    conflict = self.insert_ontology_conflict(
                        namespace=namespace,
                        candidate_name=canonical_name,
                        source_a_ref={'node_id': existing_dict['node_id'], 'definition': existing_dict['definition']},
                        source_b_ref={'source_kind': source_kind, 'definition': definition, 'expression': expression},
                        reason='Agent draft differs from human-locked ontology node',
                    )
                    return existing_dict, conflict
                if existing_dict['status'] == 'verified' and status == 'draft' and differs and authority_source != 'human':
                    conflict = self.insert_ontology_conflict(
                        namespace=namespace,
                        candidate_name=canonical_name,
                        source_a_ref={'node_id': existing_dict['node_id'], 'definition': existing_dict['definition']},
                        source_b_ref={'source_kind': source_kind, 'definition': definition, 'expression': expression},
                        reason='Agent draft differs from verified ontology node',
                    )
                    return existing_dict, conflict
                merged_aliases = list(dict.fromkeys([*existing_dict['aliases'], *aliases]))
                merged_refs = existing_dict['physical_refs'] + [
                    r for r in physical_refs if r not in existing_dict['physical_refs']
                ]
                next_status = 'verified' if existing_dict['status'] == 'verified' and authority_source != 'human' else status
                self._conn.execute(
                    'UPDATE ontology_nodes SET aliases_json = ?, definition = ?, expression = ?, source_kind = ?, '
                    'physical_refs_json = ?, status = ?, authority_source = ?, human_locked = ?, '
                    'external_md_path = COALESCE(?, external_md_path), '
                    'external_md_sha256 = COALESCE(?, external_md_sha256), '
                    'confidence = ?, updated_at = ? WHERE node_id = ?',
                    (
                        json.dumps(merged_aliases, ensure_ascii=True),
                        definition,
                        expression if expression is not None else existing_dict['expression'],
                        source_kind,
                        json.dumps(merged_refs, ensure_ascii=True),
                        next_status,
                        'human' if existing_dict['authority_source'] == 'human' else authority_source,
                        1 if (existing_dict['human_locked'] or human_locked) else 0,
                        cleaned.get('external_md_path'),
                        cleaned.get('external_md_sha256'),
                        max(confidence, existing_dict['confidence']),
                        now,
                        existing_dict['node_id'],
                    ),
                )
                self._conn.commit()
                updated = self._conn.execute(
                    'SELECT * FROM ontology_nodes WHERE node_id = ?', (existing_dict['node_id'],)
                ).fetchone()
                return self._ontology_node_to_dict(updated), None

            node_id = str(cleaned.get('node_id') or uuid.uuid4())
            self._conn.execute(
                'INSERT INTO ontology_nodes '
                '(node_id, namespace, node_type, canonical_name, aliases_json, definition, expression, '
                'source_kind, physical_refs_json, status, authority_source, human_locked, '
                'external_md_path, external_md_sha256, confidence, updated_at) '
                'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
                (
                    node_id,
                    namespace,
                    node_type,
                    canonical_name,
                    json.dumps(aliases, ensure_ascii=True),
                    definition,
                    expression,
                    source_kind,
                    json.dumps(physical_refs, ensure_ascii=True),
                    status,
                    authority_source,
                    1 if human_locked else 0,
                    cleaned.get('external_md_path'),
                    cleaned.get('external_md_sha256'),
                    confidence,
                    now,
                ),
            )
            self._conn.commit()
            created = self._conn.execute('SELECT * FROM ontology_nodes WHERE node_id = ?', (node_id,)).fetchone()
            return self._ontology_node_to_dict(created), None

    def _ontology_node_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            'node_id': row['node_id'],
            'namespace': row['namespace'],
            'node_type': row['node_type'],
            'canonical_name': row['canonical_name'],
            'aliases': json.loads(row['aliases_json']),
            'definition': row['definition'],
            'expression': row['expression'],
            'source_kind': row['source_kind'],
            'physical_refs': json.loads(row['physical_refs_json']),
            'status': row['status'],
            'authority_source': row['authority_source'],
            'human_locked': bool(row['human_locked']),
            'external_md_path': row['external_md_path'],
            'external_md_sha256': row['external_md_sha256'],
            'confidence': float(row['confidence']),
            'updated_at': float(row['updated_at']),
        }

    def list_ontology_nodes(
        self,
        *,
        namespace: str = 'default',
        status: str | None = None,
        node_type: str | None = None,
    ) -> list[dict[str, Any]]:
        # Sample: List verified ontology nodes in default namespace.
        clauses = ['namespace = ?']
        params: list[Any] = [namespace]
        if status is not None:
            clauses.append('status = ?')
            params.append(status)
        if node_type is not None:
            clauses.append('node_type = ?')
            params.append(node_type)
        where = 'WHERE ' + ' AND '.join(clauses)
        with self._lock:
            rows = self._conn.execute(
                f'SELECT * FROM ontology_nodes {where} ORDER BY confidence DESC, canonical_name ASC',
                params,
            ).fetchall()
            return [self._ontology_node_to_dict(row) for row in rows]

    def set_ontology_node_status(self, node_id: str, status: str) -> dict[str, Any] | None:
        # Sample: Mark ontology node N-1 as verified. Return updated node dict.
        with self._lock:
            self._conn.execute(
                'UPDATE ontology_nodes SET status = ?, updated_at = ? WHERE node_id = ?',
                (status, time.time(), node_id),
            )
            self._conn.commit()
            row = self._conn.execute('SELECT * FROM ontology_nodes WHERE node_id = ?', (node_id,)).fetchone()
            return self._ontology_node_to_dict(row) if row is not None else None

    def get_ontology_by_vault_path(self, external_md_path: str) -> dict[str, Any] | None:
        # Sample: Look up ontology node linked to "Ontology/orders.md". Return node dict or None.
        with self._lock:
            row = self._conn.execute(
                'SELECT * FROM ontology_nodes WHERE external_md_path = ?',
                (external_md_path,),
            ).fetchone()
            return self._ontology_node_to_dict(row) if row is not None else None

    def set_ontology_vault_ref(self, node_id: str, external_md_path: str, external_md_sha256: str) -> None:
        # Sample: Save vault path and SHA-256 digest on ontology node N-1.
        with self._lock:
            self._conn.execute(
                'UPDATE ontology_nodes SET external_md_path = ?, external_md_sha256 = ? WHERE node_id = ?',
                (external_md_path, external_md_sha256, node_id),
            )
            self._conn.commit()

    def upsert_ontology_edge(self, edge: dict[str, Any]) -> dict[str, Any]:
        # Sample: Insert directed edge from node A to node B with relation "depends_on".
        edge_id = str(edge.get('edge_id') or uuid.uuid4())
        evidence = list(edge.get('evidence', []))
        with self._lock:
            self._conn.execute(
                'INSERT INTO ontology_edges (edge_id, from_node_id, to_node_id, relation, weight, evidence_json, status) '
                'VALUES (?, ?, ?, ?, ?, ?, ?) '
                'ON CONFLICT(from_node_id, to_node_id, relation) DO UPDATE SET '
                'weight = MAX(weight, excluded.weight), status = excluded.status',
                (
                    edge_id,
                    edge['from_node_id'],
                    edge['to_node_id'],
                    edge['relation'],
                    float(edge.get('weight', 1.0)),
                    json.dumps(evidence, ensure_ascii=True),
                    edge.get('status', 'draft'),
                ),
            )
            self._conn.commit()
            row = self._conn.execute(
                'SELECT * FROM ontology_edges WHERE from_node_id = ? AND to_node_id = ? AND relation = ?',
                (edge['from_node_id'], edge['to_node_id'], edge['relation']),
            ).fetchone()
            return {
                'edge_id': row['edge_id'],
                'from_node_id': row['from_node_id'],
                'to_node_id': row['to_node_id'],
                'relation': row['relation'],
                'weight': float(row['weight']),
                'evidence': json.loads(row['evidence_json']),
                'status': row['status'],
            }

    def list_ontology_edges(self, *, status: str | None = None) -> list[dict[str, Any]]:
        # Sample: List all ontology edges or filter by status "verified".
        with self._lock:
            if status is None:
                rows = self._conn.execute('SELECT * FROM ontology_edges').fetchall()
            else:
                rows = self._conn.execute('SELECT * FROM ontology_edges WHERE status = ?', (status,)).fetchall()
            return [
                {
                    'edge_id': row['edge_id'],
                    'from_node_id': row['from_node_id'],
                    'to_node_id': row['to_node_id'],
                    'relation': row['relation'],
                    'weight': float(row['weight']),
                    'evidence': json.loads(row['evidence_json']),
                    'status': row['status'],
                }
                for row in rows
            ]

    def insert_ontology_conflict(
        self,
        *,
        namespace: str,
        candidate_name: str,
        source_a_ref: dict[str, Any],
        source_b_ref: dict[str, Any],
        reason: str,
    ) -> dict[str, Any]:
        # Sample: Record ontology definition conflict for "orders" between SQL DDL and conversation.
        conflict_id = str(uuid.uuid4())
        now = time.time()
        with self._lock:
            self._conn.execute(
                'INSERT INTO ontology_conflicts '
                '(conflict_id, namespace, candidate_name, source_a_ref_json, source_b_ref_json, reason, state, created_at) '
                "VALUES (?, ?, ?, ?, ?, ?, 'open', ?)",
                (
                    conflict_id,
                    namespace,
                    candidate_name,
                    json.dumps(source_a_ref, ensure_ascii=True),
                    json.dumps(source_b_ref, ensure_ascii=True),
                    reason,
                    now,
                ),
            )
            self._conn.commit()
        return {
            'conflict_id': conflict_id,
            'namespace': namespace,
            'candidate_name': candidate_name,
            'source_a_ref': source_a_ref,
            'source_b_ref': source_b_ref,
            'reason': reason,
            'state': 'open',
            'created_at': now,
        }

    def list_ontology_conflicts(self, *, state: str | None = 'open') -> list[dict[str, Any]]:
        # Sample: List open ontology conflicts ordered by newest first.
        with self._lock:
            if state is None:
                rows = self._conn.execute('SELECT * FROM ontology_conflicts ORDER BY created_at DESC').fetchall()
            else:
                rows = self._conn.execute(
                    'SELECT * FROM ontology_conflicts WHERE state = ? ORDER BY created_at DESC',
                    (state,),
                ).fetchall()
            return [
                {
                    'conflict_id': row['conflict_id'],
                    'namespace': row['namespace'],
                    'candidate_name': row['candidate_name'],
                    'source_a_ref': json.loads(row['source_a_ref_json']),
                    'source_b_ref': json.loads(row['source_b_ref_json']),
                    'reason': row['reason'],
                    'state': row['state'],
                    'resolved_node_id': row['resolved_node_id'],
                    'created_at': float(row['created_at']),
                    'resolved_at': float(row['resolved_at']) if row['resolved_at'] is not None else None,
                }
                for row in rows
            ]

    def resolve_ontology_conflict(self, conflict_id: str, *, state: str = 'resolved', resolved_node_id: str | None = None) -> bool:
        # Sample: Mark ontology conflict C-1 resolved with node N-1. Return True when updated.
        with self._lock:
            cur = self._conn.execute(
                'UPDATE ontology_conflicts SET state = ?, resolved_node_id = ?, resolved_at = ? WHERE conflict_id = ?',
                (state, resolved_node_id, time.time(), conflict_id),
            )
            self._conn.commit()
            return cur.rowcount == 1

    def upsert_opinion(self, opinion: dict[str, Any]) -> dict[str, Any]:
        # Sample: Insert or update architecture opinion for topic "idempotency" and stage ["design", "coding"].
        opinion_id = str(opinion.get('opinion_id') or uuid.uuid4())
        stages = list(dict.fromkeys(str(s) for s in opinion['applicable_stages']))
        now = float(opinion.get('created_at') or time.time())
        with self._lock:
            self._conn.execute(
                'INSERT INTO architecture_opinions '
                '(opinion_id, topic, applicable_stages_json, title, guidance, anti_patterns, authority, authority_source, created_at) '
                'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) '
                'ON CONFLICT(topic, title) DO UPDATE SET '
                'applicable_stages_json = excluded.applicable_stages_json, '
                'guidance = excluded.guidance, '
                'anti_patterns = excluded.anti_patterns, '
                'authority = excluded.authority',
                (
                    opinion_id,
                    opinion['topic'],
                    json.dumps(stages, ensure_ascii=True),
                    opinion['title'],
                    opinion['guidance'],
                    opinion.get('anti_patterns'),
                    opinion.get('authority', 'advisory'),
                    opinion.get('authority_source', 'human'),
                    now,
                ),
            )
            self._conn.commit()
            row = self._conn.execute(
                'SELECT * FROM architecture_opinions WHERE topic = ? AND title = ?',
                (opinion['topic'], opinion['title']),
            ).fetchone()
            return {
                'opinion_id': row['opinion_id'],
                'topic': row['topic'],
                'applicable_stages': json.loads(row['applicable_stages_json']),
                'title': row['title'],
                'guidance': row['guidance'],
                'anti_patterns': row['anti_patterns'],
                'authority': row['authority'],
                'authority_source': row['authority_source'],
                'created_at': float(row['created_at']),
            }

    def list_opinions(self) -> list[dict[str, Any]]:
        # Sample: List all stored architecture opinions ordered by authority and title.
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM architecture_opinions ORDER BY (authority = 'pinned') DESC, title ASC"
            ).fetchall()
            return [
                {
                    'opinion_id': row['opinion_id'],
                    'topic': row['topic'],
                    'applicable_stages': json.loads(row['applicable_stages_json']),
                    'title': row['title'],
                    'guidance': row['guidance'],
                    'anti_patterns': row['anti_patterns'],
                    'authority': row['authority'],
                    'authority_source': row['authority_source'],
                    'created_at': float(row['created_at']),
                }
                for row in rows
            ]

    def close(self) -> None:
        with self._lock:
            self._conn.close()


SessionStore = SqliteContextStore
