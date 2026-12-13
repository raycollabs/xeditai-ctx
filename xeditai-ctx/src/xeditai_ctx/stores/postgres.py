import json
import time
import uuid
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from typing import Any

from ..compaction import estimate_tokens
from ..sanitizer import redact_secrets

MIGRATIONS_DIR = Path(__file__).resolve().parents[4] / 'migrations' / 'postgres'


def _digest_text(text: str) -> str:
    return sha256(text.encode('utf-8')).hexdigest()


def _vector_literal(vec: list[float] | None) -> str | None:
    if vec is None:
        return None
    return '[' + ','.join(f'{float(x):.6f}' for x in vec) + ']'


def _as_json(value: Any, default: Any) -> Any:
    if value is None:
        return default
    if isinstance(value, str):
        return json.loads(value)
    return value


def _as_epoch(value: Any, fallback: float = 0.0) -> float:
    if value is None:
        return fallback
    if hasattr(value, 'timestamp'):
        return float(value.timestamp())
    return float(value)


class PostgresContextStore:
    def __init__(
        self,
        dsn: str,
        *,
        tenant_id: str = 'default',
        principal_id: str = 'default',
        redact_on_write: bool = True,
        connect_fn: Any = None,
    ) -> None:
        # Sample: Open PostgresContextStore for tenant T-1 and principal P-1 with RLS scoping.
        self.dsn = dsn
        self.tenant_id = tenant_id
        self.principal_id = principal_id
        self.redact_on_write = redact_on_write
        self._connect_fn = connect_fn

    def _open(self) -> Any:
        if self._connect_fn is not None:
            return self._connect_fn(self.dsn)
        import psycopg
        from psycopg.rows import dict_row

        return psycopg.connect(self.dsn, row_factory=dict_row)

    @contextmanager
    def _tx(self, *, set_scope: bool = True) -> Any:
        conn = self._open()
        try:
            with conn:
                if set_scope:
                    conn.execute("SELECT set_config('xeditai_ctx.tenant_id', %s, true)", (self.tenant_id,))
                    conn.execute("SELECT set_config('xeditai_ctx.principal_id', %s, true)", (self.principal_id,))
                yield conn
        finally:
            conn.close()

    def apply_migrations(self, migrations_dir: Path | None = None) -> list[str]:
        # Sample: Apply 0001 through 0004 Postgres SQL migrations in sorted order. Return applied filenames.
        directory = migrations_dir or MIGRATIONS_DIR
        files = sorted(directory.glob('*.sql'))
        if not files:
            raise FileNotFoundError(f'No SQL migration files found in {directory}')
        applied: list[str] = []
        with self._tx(set_scope=False) as conn:
            for path in files:
                conn.execute(path.read_text(encoding='utf-8'))
                applied.append(path.name)
        return applied

    def _ensure_conversation(self, conn: Any, conversation_id: str) -> None:
        conn.execute(
            'INSERT INTO xeditai_ctx.conversation (tenant_id, conversation_id, owner_principal) '
            'VALUES (%s, %s, %s) ON CONFLICT (tenant_id, conversation_id) DO NOTHING',
            (self.tenant_id, conversation_id, self.principal_id),
        )

    def append_turn(
        self,
        conversation_id: str,
        role: str,
        text: str,
        *,
        path: str | None = None,
        goal_id: str | None = None,
        token_count: int | None = None,
        stage: str | None = None,
        embedding: list[float] | None = None,
    ) -> dict[str, Any]:
        # Sample: Append sanitized user turn to Postgres conversation C-1. Return turn dict with digest.
        stored_text = str(redact_secrets(text)) if self.redact_on_write else text
        count = token_count if token_count is not None else estimate_tokens(stored_text)
        digest = _digest_text(stored_text)
        with self._tx() as conn:
            self._ensure_conversation(conn, conversation_id)
            row = conn.execute(
                'SELECT latest_turn + 1 AS next_turn FROM xeditai_ctx.conversation '
                'WHERE tenant_id = %s AND conversation_id = %s FOR UPDATE',
                (self.tenant_id, conversation_id),
            ).fetchone()
            turn_number = int(row['next_turn'])
            conn.execute(
                'INSERT INTO xeditai_ctx.turn '
                '(tenant_id, conversation_id, turn_number, role, sanitized_text, token_count, path, goal_id, stage, digest, embedding) '
                'VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector)',
                (
                    self.tenant_id,
                    conversation_id,
                    turn_number,
                    role,
                    stored_text,
                    count,
                    path,
                    goal_id,
                    stage,
                    digest,
                    _vector_literal(embedding),
                ),
            )
            conn.execute(
                'UPDATE xeditai_ctx.conversation '
                'SET latest_turn = %s, active_tokens = active_tokens + %s, updated_at = now() '
                'WHERE tenant_id = %s AND conversation_id = %s',
                (turn_number, count, self.tenant_id, conversation_id),
            )
        return {
            'turn_id': turn_number,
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
    ) -> list[dict[str, Any]]:
        # Sample: Read turns after turn 4 for C-1 from Postgres ordered by turn_number.
        with self._tx() as conn:
            if goal_id is None:
                rows = conn.execute(
                    'SELECT turn_number AS turn_id, conversation_id, turn_number, role, '
                    'sanitized_text AS text, token_count, path, goal_id, digest '
                    'FROM xeditai_ctx.turn WHERE tenant_id = %s AND conversation_id = %s '
                    'AND turn_number > %s ORDER BY turn_number ASC',
                    (self.tenant_id, conversation_id, after_turn),
                ).fetchall()
            else:
                rows = conn.execute(
                    'SELECT turn_number AS turn_id, conversation_id, turn_number, role, '
                    'sanitized_text AS text, token_count, path, goal_id, digest '
                    'FROM xeditai_ctx.turn WHERE tenant_id = %s AND conversation_id = %s '
                    'AND turn_number > %s AND goal_id = %s ORDER BY turn_number ASC',
                    (self.tenant_id, conversation_id, after_turn, goal_id),
                ).fetchall()
            return [dict(r) for r in rows]

    def total_tokens(self, conversation_id: str, *, after_turn: int = 0) -> int:
        # Sample: Sum uncovered token_count for C-1 in Postgres.
        with self._tx() as conn:
            row = conn.execute(
                'SELECT COALESCE(SUM(token_count), 0) AS total FROM xeditai_ctx.turn '
                'WHERE tenant_id = %s AND conversation_id = %s AND turn_number > %s',
                (self.tenant_id, conversation_id, after_turn),
            ).fetchone()
            return int(row['total'])

    def latest_summary(self, conversation_id: str) -> dict[str, Any] | None:
        # Sample: Fetch latest summary_head revision for C-1 from Postgres.
        with self._tx() as conn:
            row = conn.execute(
                'SELECT revision, covered_turn, head_body, input_digest '
                'FROM xeditai_ctx.summary_head WHERE tenant_id = %s AND conversation_id = %s '
                'ORDER BY revision DESC LIMIT 1',
                (self.tenant_id, conversation_id),
            ).fetchone()
            if row is None:
                return None
            return {
                'revision': int(row['revision']),
                'coveredTurn': int(row['covered_turn']),
                'summary': row['head_body'],
                'digest': row['input_digest'],
            }

    def save_summary(self, conversation_id: str, covered_turn: int, summary: dict[str, Any]) -> dict[str, Any]:
        # Sample: Save immutable summary_head revision for C-1 in Postgres.
        cleaned = redact_secrets(summary) if self.redact_on_write else summary
        payload = json.dumps(cleaned, sort_keys=True, ensure_ascii=True)
        digest = _digest_text(payload)
        with self._tx() as conn:
            cur = conn.execute(
                'SELECT COALESCE(MAX(revision), 0) + 1 AS rev FROM xeditai_ctx.summary_head '
                'WHERE tenant_id = %s AND conversation_id = %s',
                (self.tenant_id, conversation_id),
            ).fetchone()
            revision = int(cur['rev'])
            conn.execute(
                'INSERT INTO xeditai_ctx.summary_head '
                '(tenant_id, conversation_id, revision, covered_turn, head_body, input_digest) '
                'VALUES (%s, %s, %s, %s, %s::jsonb, %s)',
                (self.tenant_id, conversation_id, revision, covered_turn, payload, digest),
            )
            conn.execute(
                'UPDATE xeditai_ctx.conversation SET covered_turn = %s, head_revision = %s, updated_at = now() '
                'WHERE tenant_id = %s AND conversation_id = %s',
                (covered_turn, revision, self.tenant_id, conversation_id),
            )
        return {'revision': revision, 'coveredTurn': covered_turn, 'summary': cleaned, 'digest': digest}

    def save_node(
        self,
        conversation_id: str,
        level: int,
        first_turn: int,
        last_turn: int,
        body: dict[str, Any],
        token_count: int = 0,
    ) -> dict[str, Any]:
        # Sample: Persist level-0 summary_node for turns 1 to 12 in Postgres.
        cleaned = redact_secrets(body) if self.redact_on_write else body
        payload = json.dumps(cleaned, sort_keys=True, ensure_ascii=True)
        digest = _digest_text(payload)
        with self._tx() as conn:
            conn.execute(
                'INSERT INTO xeditai_ctx.summary_node '
                '(tenant_id, conversation_id, level, first_turn, last_turn, body, token_count, digest) '
                'VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s, %s) ON CONFLICT DO NOTHING',
                (self.tenant_id, conversation_id, level, first_turn, last_turn, payload, token_count, digest),
            )
        return {
            'conversation_id': conversation_id,
            'level': level,
            'first': first_turn,
            'last': last_turn,
            'body': cleaned,
            'token_count': token_count,
            'digest': digest,
        }

    def list_nodes(self, conversation_id: str) -> list[dict[str, Any]]:
        # Sample: List summary_node rows for C-1 from Postgres.
        with self._tx() as conn:
            rows = conn.execute(
                'SELECT conversation_id, level, first_turn, last_turn, body, token_count, digest '
                'FROM xeditai_ctx.summary_node WHERE tenant_id = %s AND conversation_id = %s '
                'ORDER BY first_turn ASC, level DESC',
                (self.tenant_id, conversation_id),
            ).fetchall()
            return [
                {
                    'conversation_id': r['conversation_id'],
                    'level': int(r['level']),
                    'first': int(r['first_turn']),
                    'last': int(r['last_turn']),
                    'body': r['body'],
                    'token_count': int(r['token_count']),
                    'digest': r['digest'],
                }
                for r in rows
            ]

    def search_turns(
        self,
        query: str,
        *,
        conversation_id: str | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        # Sample: Search Postgres tsvector index across all tenant conversations or scoped to C-1.
        with self._tx() as conn:
            if conversation_id is None:
                rows = conn.execute(
                    "SELECT turn_number AS turn_id, conversation_id, turn_number, role, "
                    "sanitized_text AS text, token_count, path, goal_id, digest, "
                    "ts_rank(tsv, plainto_tsquery('english', %s)) AS match_count "
                    "FROM xeditai_ctx.turn WHERE tenant_id = %s "
                    "AND tsv @@ plainto_tsquery('english', %s) "
                    'ORDER BY match_count DESC, created_at DESC LIMIT %s',
                    (query, self.tenant_id, query, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT turn_number AS turn_id, conversation_id, turn_number, role, "
                    "sanitized_text AS text, token_count, path, goal_id, digest, "
                    "ts_rank(tsv, plainto_tsquery('english', %s)) AS match_count "
                    "FROM xeditai_ctx.turn WHERE tenant_id = %s AND conversation_id = %s "
                    "AND tsv @@ plainto_tsquery('english', %s) "
                    'ORDER BY match_count DESC, turn_number DESC LIMIT %s',
                    (query, self.tenant_id, conversation_id, query, limit),
                ).fetchall()
            return [dict(r) for r in rows]

    def upsert_conversation_stage(
        self,
        conversation_id: str,
        current_stage: str,
        predicted_next_stage: str,
        confidence: float,
    ) -> dict[str, Any]:
        # Sample: Save stage "coding" and predicted next "testing" for C-1 in Postgres.
        now = time.time()
        with self._tx() as conn:
            conn.execute(
                'INSERT INTO xeditai_ctx.conversation '
                '(tenant_id, conversation_id, owner_principal, current_stage, predicted_next_stage, stage_confidence) '
                'VALUES (%s, %s, %s, %s, %s, %s) '
                'ON CONFLICT (tenant_id, conversation_id) DO UPDATE SET '
                'current_stage = EXCLUDED.current_stage, '
                'predicted_next_stage = EXCLUDED.predicted_next_stage, '
                'stage_confidence = EXCLUDED.stage_confidence, '
                'updated_at = now()',
                (self.tenant_id, conversation_id, self.principal_id, current_stage, predicted_next_stage, confidence),
            )
        return {
            'conversation_id': conversation_id,
            'current_stage': current_stage,
            'predicted_next_stage': predicted_next_stage,
            'stage_confidence': confidence,
            'updated_at': now,
        }

    def get_conversation_stage(self, conversation_id: str) -> dict[str, Any] | None:
        # Sample: Read stage metadata for C-1 from Postgres. Return None if C-1 has no stage row.
        with self._tx() as conn:
            row = conn.execute(
                'SELECT conversation_id, current_stage, predicted_next_stage, stage_confidence, '
                'EXTRACT(EPOCH FROM updated_at) AS updated_at '
                'FROM xeditai_ctx.conversation WHERE tenant_id = %s AND conversation_id = %s',
                (self.tenant_id, conversation_id),
            ).fetchone()
            if row is None:
                return None
            return {
                'conversation_id': row['conversation_id'],
                'current_stage': row['current_stage'],
                'predicted_next_stage': row['predicted_next_stage'],
                'stage_confidence': float(row['stage_confidence']),
                'updated_at': _as_epoch(row['updated_at']),
            }

    def insert_action_summary(self, record: dict[str, Any]) -> dict[str, Any]:
        # Sample: Store summarized action for turns 1 to 4 of C-1 in Postgres. Return saved action dict.
        action_id = str(record.get('action_id') or uuid.uuid4())
        now = float(record.get('created_at') or time.time())
        cleaned = redact_secrets(record) if self.redact_on_write else dict(record)
        prompts = list(cleaned.get('predicted_next_prompts', []))
        raw_refs = cleaned.get('active_refs', [])
        refs = dict(raw_refs) if isinstance(raw_refs, dict) else list(raw_refs)
        bundle = cleaned.get('prewarmed_bundle')
        with self._tx() as conn:
            self._ensure_conversation(conn, str(cleaned['conversation_id']))
            conn.execute(
                'INSERT INTO xeditai_ctx.action_summary '
                '(action_id, tenant_id, conversation_id, turn_start, turn_end, stage, predicted_next_stage, '
                'action_summary, predicted_next_prompts, active_refs, head_revision, prewarmed_bundle, '
                'matched_count, created_at) '
                'VALUES (%s::uuid, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s::jsonb, %s, to_timestamp(%s))',
                (
                    action_id,
                    self.tenant_id,
                    cleaned['conversation_id'],
                    int(cleaned['turn_start']),
                    int(cleaned['turn_end']),
                    cleaned['stage'],
                    cleaned['predicted_next_stage'],
                    cleaned['action_summary'],
                    prompts,
                    json.dumps(refs, ensure_ascii=True),
                    int(cleaned.get('head_revision', 0)),
                    json.dumps(bundle, ensure_ascii=True) if bundle is not None else None,
                    int(cleaned.get('matched_count', 0)),
                    now,
                ),
            )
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
        # Sample: List recent action summaries for C-1 in Postgres ordered newest first.
        with self._tx() as conn:
            rows = conn.execute(
                'SELECT action_id::text AS action_id, conversation_id, turn_start, turn_end, stage, '
                'predicted_next_stage, action_summary, predicted_next_prompts, active_refs, head_revision, '
                'prewarmed_bundle, matched_count, EXTRACT(EPOCH FROM created_at) AS created_at '
                'FROM xeditai_ctx.action_summary WHERE tenant_id = %s AND conversation_id = %s '
                'ORDER BY turn_end DESC, created_at DESC LIMIT %s',
                (self.tenant_id, conversation_id, limit),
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
                    'predicted_next_prompts': list(row['predicted_next_prompts'] or []),
                    'active_refs': _as_json(row['active_refs'], []),
                    'head_revision': int(row['head_revision']),
                    'prewarmed_bundle': _as_json(row['prewarmed_bundle'], None),
                    'matched_count': int(row['matched_count']),
                    'created_at': _as_epoch(row['created_at']),
                }
                for row in rows
            ]

    def increment_action_match(self, action_id: str) -> None:
        # Sample: Increment matched_count on action A-1 in Postgres after a fast-path prompt hit.
        with self._tx() as conn:
            conn.execute(
                'UPDATE xeditai_ctx.action_summary SET matched_count = matched_count + 1 '
                'WHERE tenant_id = %s AND action_id = %s::uuid',
                (self.tenant_id, action_id),
            )

    def enqueue_job(
        self,
        conversation_id: str,
        job_kind: str,
        payload: dict[str, Any] | None = None,
        *,
        due_at: float | None = None,
    ) -> str:
        # Sample: Enqueue background_job row in Postgres. Return job_id UUID.
        job_id = str(uuid.uuid4())
        with self._tx() as conn:
            conn.execute(
                'INSERT INTO xeditai_ctx.background_job '
                '(job_id, tenant_id, conversation_id, job_kind, payload, due_at) '
                'VALUES (%s::uuid, %s, %s, %s, %s::jsonb, to_timestamp(%s))',
                (
                    job_id,
                    self.tenant_id,
                    conversation_id,
                    job_kind,
                    json.dumps(payload or {}, ensure_ascii=True),
                    time.time() if due_at is None else due_at,
                ),
            )
        return job_id

    def claim_job(
        self,
        worker_id: str,
        *,
        lease_seconds: float = 30.0,
        now: float | None = None,
    ) -> dict[str, Any] | None:
        # Sample: Claim one due job using FOR UPDATE SKIP LOCKED in Postgres. Return claimed job or None.
        ts = time.time() if now is None else now
        lease_until = ts + lease_seconds
        with self._tx() as conn:
            row = conn.execute(
                'WITH picked AS ('
                '  SELECT job_id FROM xeditai_ctx.background_job '
                '  WHERE tenant_id = %s '
                '  AND ((state = %s AND due_at <= to_timestamp(%s)) OR (state = %s AND lease_until <= to_timestamp(%s))) '
                '  ORDER BY due_at ASC, created_at ASC LIMIT 1 FOR UPDATE SKIP LOCKED'
                ') '
                'UPDATE xeditai_ctx.background_job j '
                'SET state = %s, attempts = j.attempts + 1, worker_id = %s, '
                'lease_until = to_timestamp(%s) '
                'FROM picked WHERE j.job_id = picked.job_id '
                'RETURNING j.job_id::text AS job_id, j.conversation_id, j.job_kind, j.payload, j.attempts',
                (self.tenant_id, 'pending', ts, 'running', ts, 'running', worker_id, lease_until),
            ).fetchone()
            if row is None:
                return None
            return {
                'job_id': row['job_id'],
                'conversation_id': row['conversation_id'],
                'job_kind': row['job_kind'],
                'payload': _as_json(row['payload'], {}),
                'attempts': int(row['attempts']),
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
        # Sample: Extend lease for running job J-1 in Postgres. Return False if lease was lost.
        ts = time.time() if now is None else now
        with self._tx() as conn:
            row = conn.execute(
                'UPDATE xeditai_ctx.background_job SET lease_until = to_timestamp(%s) '
                "WHERE tenant_id = %s AND job_id = %s::uuid AND worker_id = %s AND state = 'running' "
                'RETURNING job_id::text AS job_id',
                (ts + lease_seconds, self.tenant_id, job_id, worker_id),
            ).fetchone()
            return row is not None

    def finish_job(self, job_id: str, worker_id: str, *, now: float | None = None) -> bool:
        # Sample: Mark job J-1 succeeded for worker W-1 in Postgres. Return True if still owned.
        ts = time.time() if now is None else now
        with self._tx() as conn:
            row = conn.execute(
                "UPDATE xeditai_ctx.background_job SET state = 'succeeded', lease_until = NULL, "
                'finished_at = to_timestamp(%s) '
                "WHERE tenant_id = %s AND job_id = %s::uuid AND worker_id = %s AND state = 'running' "
                'RETURNING job_id::text AS job_id',
                (ts, self.tenant_id, job_id, worker_id),
            ).fetchone()
            return row is not None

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
        # Sample: Fail job J-1 in Postgres. Requeue pending below max_attempts or mark dead at max_attempts.
        ts = time.time() if now is None else now
        with self._tx() as conn:
            row = conn.execute(
                'SELECT attempts FROM xeditai_ctx.background_job '
                "WHERE tenant_id = %s AND job_id = %s::uuid AND worker_id = %s AND state = 'running'",
                (self.tenant_id, job_id, worker_id),
            ).fetchone()
            if row is None:
                return 'stale'
            attempts = int(row['attempts'])
            if attempts >= max_attempts:
                conn.execute(
                    "UPDATE xeditai_ctx.background_job SET state = 'dead', lease_until = NULL, "
                    'last_error = %s, finished_at = to_timestamp(%s) '
                    'WHERE tenant_id = %s AND job_id = %s::uuid',
                    (error[:500], ts, self.tenant_id, job_id),
                )
                return 'dead'
            conn.execute(
                "UPDATE xeditai_ctx.background_job SET state = 'pending', lease_until = NULL, "
                'due_at = to_timestamp(%s), last_error = %s '
                'WHERE tenant_id = %s AND job_id = %s::uuid',
                (ts + retry_delay, error[:500], self.tenant_id, job_id),
            )
            return 'pending'

    def _memory_row_to_dict(self, row: dict[str, Any]) -> dict[str, Any]:
        content = str(row['content'])
        return {
            'memory_id': str(row['memory_id']),
            'source_conversation': str(row['source_conversation']),
            'source_turns': [int(x) for x in (row.get('source_turns') or [])],
            'kind': str(row['kind']),
            'topic_tags': [str(x) for x in (row.get('topic_tags') or [])],
            'content': content,
            'refs': _as_json(row.get('refs'), []),
            'utility_score': float(row.get('utility_score', 1.0)),
            'recall_count': int(row.get('recall_count', 0)),
            'status': str(row.get('status', 'active')),
            'superseded_by': str(row['superseded_by']) if row.get('superseded_by') is not None else None,
            'authority_source': str(row.get('authority_source', 'agent')),
            'human_locked': bool(row.get('human_locked', False)),
            'external_md_path': row.get('external_md_path'),
            'external_md_sha256': row.get('external_md_sha256'),
            'digest': _digest_text(content),
            'created_at': _as_epoch(row.get('created_at')),
            'last_recalled_at': _as_epoch(row.get('last_recalled_at')) if row.get('last_recalled_at') is not None else None,
        }

    def insert_memory_item(self, item: dict[str, Any]) -> dict[str, Any]:
        # Sample: Insert active memory item for C-1 in Postgres. Return stored memory dict.
        now = float(item.get('created_at') or time.time())
        cleaned = redact_secrets(item) if self.redact_on_write else dict(item)
        content = str(cleaned['content'])
        memory_id = str(cleaned.get('memory_id') or uuid.uuid4())
        turns = [int(x) for x in cleaned.get('source_turns', [])]
        tags = [str(x) for x in cleaned.get('topic_tags', [])]
        refs = list(cleaned.get('refs', []))
        with self._tx() as conn:
            existing = conn.execute(
                'SELECT memory_id::text AS memory_id, source_conversation, source_turns, kind, topic_tags, '
                'content, refs, utility_score, recall_count, status, superseded_by::text AS superseded_by, '
                'authority_source, human_locked, external_md_path, external_md_sha256, '
                'EXTRACT(EPOCH FROM created_at) AS created_at, '
                'EXTRACT(EPOCH FROM last_recalled_at) AS last_recalled_at '
                'FROM xeditai_ctx.memory_item '
                "WHERE tenant_id = %s AND source_conversation = %s AND content = %s AND status = 'active' LIMIT 1",
                (self.tenant_id, cleaned['source_conversation'], content),
            ).fetchone()
            if existing is not None:
                return self._memory_row_to_dict(dict(existing))
            row = conn.execute(
                'INSERT INTO xeditai_ctx.memory_item '
                '(memory_id, tenant_id, owner_principal, source_conversation, source_turns, kind, topic_tags, '
                'content, refs, utility_score, recall_count, status, superseded_by, authority_source, '
                'human_locked, external_md_path, external_md_sha256, created_at, last_recalled_at) '
                'VALUES (%s::uuid, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s::uuid, %s, %s, %s, %s, '
                'to_timestamp(%s), %s) '
                'RETURNING memory_id::text AS memory_id, source_conversation, source_turns, kind, topic_tags, '
                'content, refs, utility_score, recall_count, status, superseded_by::text AS superseded_by, '
                'authority_source, human_locked, external_md_path, external_md_sha256, '
                'EXTRACT(EPOCH FROM created_at) AS created_at, '
                'EXTRACT(EPOCH FROM last_recalled_at) AS last_recalled_at',
                (
                    memory_id,
                    self.tenant_id,
                    self.principal_id,
                    cleaned['source_conversation'],
                    turns,
                    cleaned.get('kind', 'fact'),
                    tags,
                    content,
                    json.dumps(refs, ensure_ascii=True),
                    float(cleaned.get('utility_score', 1.0)),
                    int(cleaned.get('recall_count', 0)),
                    cleaned.get('status', 'active'),
                    cleaned.get('superseded_by'),
                    cleaned.get('authority_source', 'agent'),
                    bool(cleaned.get('human_locked', False)),
                    cleaned.get('external_md_path'),
                    cleaned.get('external_md_sha256'),
                    now,
                    None,
                ),
            ).fetchone()
            return self._memory_row_to_dict(dict(row))

    def list_memory_items(
        self,
        *,
        status: str | None = 'active',
        kind: str | None = None,
        exclude_conversation: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        # Sample: List active promoted memory items in Postgres excluding C-1.
        clauses = ['tenant_id = %s']
        params: list[Any] = [self.tenant_id]
        if status is not None:
            clauses.append('status = %s')
            params.append(status)
        if kind is not None:
            clauses.append('kind = %s')
            params.append(kind)
        if exclude_conversation is not None:
            clauses.append('source_conversation <> %s')
            params.append(exclude_conversation)
        params.append(limit)
        where = ' AND '.join(clauses)
        with self._tx() as conn:
            rows = conn.execute(
                'SELECT memory_id::text AS memory_id, source_conversation, source_turns, kind, topic_tags, '
                'content, refs, utility_score, recall_count, status, superseded_by::text AS superseded_by, '
                'authority_source, human_locked, external_md_path, external_md_sha256, '
                'EXTRACT(EPOCH FROM created_at) AS created_at, '
                'EXTRACT(EPOCH FROM last_recalled_at) AS last_recalled_at '
                f'FROM xeditai_ctx.memory_item WHERE {where} '
                'ORDER BY utility_score DESC, created_at DESC LIMIT %s',
                tuple(params),
            ).fetchall()
            return [self._memory_row_to_dict(dict(r)) for r in rows]

    def record_memory_recall(self, memory_id: str) -> None:
        # Sample: Increment recall_count and update last_recalled_at for memory M-1 in Postgres.
        with self._tx() as conn:
            conn.execute(
                'UPDATE xeditai_ctx.memory_item SET recall_count = recall_count + 1, last_recalled_at = now() '
                'WHERE tenant_id = %s AND memory_id = %s::uuid',
                (self.tenant_id, memory_id),
            )

    def supersede_memory_item(self, old_memory_id: str, new_memory_id: str, *, allow_human_override: bool = False) -> bool:
        # Sample: Mark agent memory M-1 superseded by M-2 in Postgres. Keep human_locked M-1 intact.
        with self._tx() as conn:
            row = conn.execute(
                'SELECT human_locked, authority_source FROM xeditai_ctx.memory_item '
                'WHERE tenant_id = %s AND memory_id = %s::uuid',
                (self.tenant_id, old_memory_id),
            ).fetchone()
            if row is None:
                return False
            if not allow_human_override and (bool(row['human_locked']) or row['authority_source'] == 'human'):
                return False
            conn.execute(
                "UPDATE xeditai_ctx.memory_item SET status = 'superseded', superseded_by = %s::uuid "
                'WHERE tenant_id = %s AND memory_id = %s::uuid',
                (new_memory_id, self.tenant_id, old_memory_id),
            )
            return True

    def get_memory_by_vault_path(self, external_md_path: str) -> dict[str, Any] | None:
        # Sample: Look up memory item linked to "Memories/constraint_1.md" in Postgres.
        with self._tx() as conn:
            row = conn.execute(
                'SELECT memory_id::text AS memory_id, source_conversation, source_turns, kind, topic_tags, '
                'content, refs, utility_score, recall_count, status, superseded_by::text AS superseded_by, '
                'authority_source, human_locked, external_md_path, external_md_sha256, '
                'EXTRACT(EPOCH FROM created_at) AS created_at, '
                'EXTRACT(EPOCH FROM last_recalled_at) AS last_recalled_at '
                'FROM xeditai_ctx.memory_item WHERE tenant_id = %s AND external_md_path = %s LIMIT 1',
                (self.tenant_id, external_md_path),
            ).fetchone()
            return self._memory_row_to_dict(dict(row)) if row is not None else None

    def set_memory_vault_ref(self, memory_id: str, external_md_path: str, external_md_sha256: str) -> None:
        # Sample: Save vault path and SHA-256 digest on memory M-1 in Postgres.
        with self._tx() as conn:
            conn.execute(
                'UPDATE xeditai_ctx.memory_item SET external_md_path = %s, external_md_sha256 = %s '
                'WHERE tenant_id = %s AND memory_id = %s::uuid',
                (external_md_path, external_md_sha256, self.tenant_id, memory_id),
            )

    def update_human_memory_from_vault(self, memory_id: str, content: str, external_md_sha256: str) -> None:
        # Sample: Update memory M-1 from Obsidian edit in Postgres and set human_locked.
        stored_content = str(redact_secrets(content)) if self.redact_on_write else content
        with self._tx() as conn:
            conn.execute(
                "UPDATE xeditai_ctx.memory_item SET content = %s, authority_source = 'human', "
                'human_locked = true, external_md_sha256 = %s '
                'WHERE tenant_id = %s AND memory_id = %s::uuid',
                (stored_content, external_md_sha256, self.tenant_id, memory_id),
            )

    def _ontology_node_to_dict(self, row: dict[str, Any]) -> dict[str, Any]:
        return {
            'node_id': str(row['node_id']),
            'namespace': str(row['namespace']),
            'node_type': str(row['node_type']),
            'canonical_name': str(row['canonical_name']),
            'aliases': [str(a) for a in (row.get('aliases') or [])],
            'definition': str(row['definition']),
            'expression': row.get('expression'),
            'source_kind': str(row.get('source_kind', 'conversation')),
            'physical_refs': _as_json(row.get('physical_refs'), []),
            'status': str(row.get('status', 'draft')),
            'authority_source': str(row.get('authority_source', 'agent')),
            'human_locked': bool(row.get('human_locked', False)),
            'external_md_path': row.get('external_md_path'),
            'external_md_sha256': row.get('external_md_sha256'),
            'confidence': float(row.get('confidence', 0.5)),
            'updated_at': _as_epoch(row.get('updated_at')),
        }

    def upsert_ontology_node(self, node: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
        # Sample: Upsert ontology node "jwt_guard" in Postgres. Record conflict on protected overwrite.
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

        with self._tx() as conn:
            existing = conn.execute(
                'SELECT node_id::text AS node_id, namespace, node_type, canonical_name, aliases, definition, '
                'expression, source_kind, physical_refs, status, authority_source, human_locked, '
                'external_md_path, external_md_sha256, confidence, EXTRACT(EPOCH FROM updated_at) AS updated_at '
                'FROM xeditai_ctx.ontology_node '
                'WHERE tenant_id = %s AND namespace = %s AND node_type = %s AND canonical_name = %s',
                (self.tenant_id, namespace, node_type, canonical_name),
            ).fetchone()
            if existing is not None:
                existing_dict = self._ontology_node_to_dict(dict(existing))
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
                updated = conn.execute(
                    'UPDATE xeditai_ctx.ontology_node SET aliases = %s, definition = %s, expression = %s, '
                    'source_kind = %s, physical_refs = %s::jsonb, status = %s, authority_source = %s, '
                    'human_locked = %s, external_md_path = COALESCE(%s, external_md_path), '
                    'external_md_sha256 = COALESCE(%s, external_md_sha256), confidence = %s, updated_at = now() '
                    'WHERE tenant_id = %s AND node_id = %s::uuid '
                    'RETURNING node_id::text AS node_id, namespace, node_type, canonical_name, aliases, definition, '
                    'expression, source_kind, physical_refs, status, authority_source, human_locked, '
                    'external_md_path, external_md_sha256, confidence, EXTRACT(EPOCH FROM updated_at) AS updated_at',
                    (
                        merged_aliases,
                        definition,
                        expression if expression is not None else existing_dict['expression'],
                        source_kind,
                        json.dumps(merged_refs, ensure_ascii=True),
                        next_status,
                        'human' if existing_dict['authority_source'] == 'human' else authority_source,
                        bool(existing_dict['human_locked'] or human_locked),
                        cleaned.get('external_md_path'),
                        cleaned.get('external_md_sha256'),
                        max(confidence, existing_dict['confidence']),
                        self.tenant_id,
                        existing_dict['node_id'],
                    ),
                ).fetchone()
                return self._ontology_node_to_dict(dict(updated)), None

            node_id = str(cleaned.get('node_id') or uuid.uuid4())
            created = conn.execute(
                'INSERT INTO xeditai_ctx.ontology_node '
                '(node_id, tenant_id, owner_principal, namespace, node_type, canonical_name, aliases, definition, '
                'expression, source_kind, physical_refs, status, authority_source, human_locked, '
                'external_md_path, external_md_sha256, confidence) '
                'VALUES (%s::uuid, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s, %s, %s) '
                'RETURNING node_id::text AS node_id, namespace, node_type, canonical_name, aliases, definition, '
                'expression, source_kind, physical_refs, status, authority_source, human_locked, '
                'external_md_path, external_md_sha256, confidence, EXTRACT(EPOCH FROM updated_at) AS updated_at',
                (
                    node_id,
                    self.tenant_id,
                    self.principal_id,
                    namespace,
                    node_type,
                    canonical_name,
                    aliases,
                    definition,
                    expression,
                    source_kind,
                    json.dumps(physical_refs, ensure_ascii=True),
                    status,
                    authority_source,
                    human_locked,
                    cleaned.get('external_md_path'),
                    cleaned.get('external_md_sha256'),
                    confidence,
                ),
            ).fetchone()
            return self._ontology_node_to_dict(dict(created)), None

    def list_ontology_nodes(
        self,
        *,
        namespace: str = 'default',
        status: str | None = None,
        node_type: str | None = None,
    ) -> list[dict[str, Any]]:
        # Sample: List verified ontology nodes in default namespace from Postgres.
        clauses = ['tenant_id = %s', 'namespace = %s']
        params: list[Any] = [self.tenant_id, namespace]
        if status is not None:
            clauses.append('status = %s')
            params.append(status)
        if node_type is not None:
            clauses.append('node_type = %s')
            params.append(node_type)
        where = ' AND '.join(clauses)
        with self._tx() as conn:
            rows = conn.execute(
                'SELECT node_id::text AS node_id, namespace, node_type, canonical_name, aliases, definition, '
                'expression, source_kind, physical_refs, status, authority_source, human_locked, '
                'external_md_path, external_md_sha256, confidence, EXTRACT(EPOCH FROM updated_at) AS updated_at '
                f'FROM xeditai_ctx.ontology_node WHERE {where} ORDER BY confidence DESC, canonical_name ASC',
                tuple(params),
            ).fetchall()
            return [self._ontology_node_to_dict(dict(r)) for r in rows]

    def set_ontology_node_status(self, node_id: str, status: str) -> dict[str, Any] | None:
        # Sample: Mark ontology node N-1 as verified in Postgres. Return updated node dict.
        with self._tx() as conn:
            row = conn.execute(
                'UPDATE xeditai_ctx.ontology_node SET status = %s, updated_at = now() '
                'WHERE tenant_id = %s AND node_id = %s::uuid '
                'RETURNING node_id::text AS node_id, namespace, node_type, canonical_name, aliases, definition, '
                'expression, source_kind, physical_refs, status, authority_source, human_locked, '
                'external_md_path, external_md_sha256, confidence, EXTRACT(EPOCH FROM updated_at) AS updated_at',
                (status, self.tenant_id, node_id),
            ).fetchone()
            return self._ontology_node_to_dict(dict(row)) if row is not None else None

    def get_ontology_by_vault_path(self, external_md_path: str) -> dict[str, Any] | None:
        # Sample: Look up ontology node linked to "Ontology/orders.md" in Postgres.
        with self._tx() as conn:
            row = conn.execute(
                'SELECT node_id::text AS node_id, namespace, node_type, canonical_name, aliases, definition, '
                'expression, source_kind, physical_refs, status, authority_source, human_locked, '
                'external_md_path, external_md_sha256, confidence, EXTRACT(EPOCH FROM updated_at) AS updated_at '
                'FROM xeditai_ctx.ontology_node WHERE tenant_id = %s AND external_md_path = %s LIMIT 1',
                (self.tenant_id, external_md_path),
            ).fetchone()
            return self._ontology_node_to_dict(dict(row)) if row is not None else None

    def set_ontology_vault_ref(self, node_id: str, external_md_path: str, external_md_sha256: str) -> None:
        # Sample: Save vault path and SHA-256 digest on ontology node N-1 in Postgres.
        with self._tx() as conn:
            conn.execute(
                'UPDATE xeditai_ctx.ontology_node SET external_md_path = %s, external_md_sha256 = %s '
                'WHERE tenant_id = %s AND node_id = %s::uuid',
                (external_md_path, external_md_sha256, self.tenant_id, node_id),
            )

    def upsert_ontology_edge(self, edge: dict[str, Any]) -> dict[str, Any]:
        # Sample: Insert directed edge from node A to node B with relation "depends_on" in Postgres.
        edge_id = str(edge.get('edge_id') or uuid.uuid4())
        evidence = list(edge.get('evidence', []))
        with self._tx() as conn:
            row = conn.execute(
                'INSERT INTO xeditai_ctx.ontology_edge '
                '(edge_id, tenant_id, from_node_id, to_node_id, relation, weight, evidence, status) '
                'VALUES (%s::uuid, %s, %s::uuid, %s::uuid, %s, %s, %s::jsonb, %s) '
                'ON CONFLICT (tenant_id, from_node_id, to_node_id, relation) DO UPDATE SET '
                'weight = GREATEST(xeditai_ctx.ontology_edge.weight, EXCLUDED.weight), status = EXCLUDED.status '
                'RETURNING edge_id::text AS edge_id, from_node_id::text AS from_node_id, '
                'to_node_id::text AS to_node_id, relation, weight, evidence, status',
                (
                    edge_id,
                    self.tenant_id,
                    edge['from_node_id'],
                    edge['to_node_id'],
                    edge['relation'],
                    float(edge.get('weight', 1.0)),
                    json.dumps(evidence, ensure_ascii=True),
                    edge.get('status', 'draft'),
                ),
            ).fetchone()
            return {
                'edge_id': str(row['edge_id']),
                'from_node_id': str(row['from_node_id']),
                'to_node_id': str(row['to_node_id']),
                'relation': str(row['relation']),
                'weight': float(row['weight']),
                'evidence': _as_json(row['evidence'], []),
                'status': str(row['status']),
            }

    def list_ontology_edges(self, *, status: str | None = None) -> list[dict[str, Any]]:
        # Sample: List all ontology edges in Postgres or filter by status "verified".
        with self._tx() as conn:
            if status is None:
                rows = conn.execute(
                    'SELECT edge_id::text AS edge_id, from_node_id::text AS from_node_id, '
                    'to_node_id::text AS to_node_id, relation, weight, evidence, status '
                    'FROM xeditai_ctx.ontology_edge WHERE tenant_id = %s',
                    (self.tenant_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    'SELECT edge_id::text AS edge_id, from_node_id::text AS from_node_id, '
                    'to_node_id::text AS to_node_id, relation, weight, evidence, status '
                    'FROM xeditai_ctx.ontology_edge WHERE tenant_id = %s AND status = %s',
                    (self.tenant_id, status),
                ).fetchall()
            return [
                {
                    'edge_id': str(r['edge_id']),
                    'from_node_id': str(r['from_node_id']),
                    'to_node_id': str(r['to_node_id']),
                    'relation': str(r['relation']),
                    'weight': float(r['weight']),
                    'evidence': _as_json(r['evidence'], []),
                    'status': str(r['status']),
                }
                for r in rows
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
        # Sample: Record ontology definition conflict for "orders" in Postgres.
        conflict_id = str(uuid.uuid4())
        now = time.time()
        with self._tx() as conn:
            conn.execute(
                'INSERT INTO xeditai_ctx.ontology_conflict '
                '(conflict_id, tenant_id, namespace, candidate_name, source_a_ref, source_b_ref, reason, state, created_at) '
                "VALUES (%s::uuid, %s, %s, %s, %s::jsonb, %s::jsonb, %s, 'open', to_timestamp(%s))",
                (
                    conflict_id,
                    self.tenant_id,
                    namespace,
                    candidate_name,
                    json.dumps(source_a_ref, ensure_ascii=True),
                    json.dumps(source_b_ref, ensure_ascii=True),
                    reason,
                    now,
                ),
            )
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
        # Sample: List open ontology conflicts in Postgres ordered newest first.
        with self._tx() as conn:
            if state is None:
                rows = conn.execute(
                    'SELECT conflict_id::text AS conflict_id, namespace, candidate_name, '
                    'source_a_ref, source_b_ref, reason, state, resolved_node_id::text AS resolved_node_id, '
                    'EXTRACT(EPOCH FROM created_at) AS created_at, '
                    'EXTRACT(EPOCH FROM resolved_at) AS resolved_at '
                    'FROM xeditai_ctx.ontology_conflict WHERE tenant_id = %s ORDER BY created_at DESC',
                    (self.tenant_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    'SELECT conflict_id::text AS conflict_id, namespace, candidate_name, '
                    'source_a_ref, source_b_ref, reason, state, resolved_node_id::text AS resolved_node_id, '
                    'EXTRACT(EPOCH FROM created_at) AS created_at, '
                    'EXTRACT(EPOCH FROM resolved_at) AS resolved_at '
                    'FROM xeditai_ctx.ontology_conflict WHERE tenant_id = %s AND state = %s '
                    'ORDER BY created_at DESC',
                    (self.tenant_id, state),
                ).fetchall()
            return [
                {
                    'conflict_id': str(r['conflict_id']),
                    'namespace': str(r['namespace']),
                    'candidate_name': str(r['candidate_name']),
                    'source_a_ref': _as_json(r['source_a_ref'], {}),
                    'source_b_ref': _as_json(r['source_b_ref'], {}),
                    'reason': str(r['reason']),
                    'state': str(r['state']),
                    'resolved_node_id': str(r['resolved_node_id']) if r['resolved_node_id'] is not None else None,
                    'created_at': _as_epoch(r['created_at']),
                    'resolved_at': _as_epoch(r['resolved_at']) if r['resolved_at'] is not None else None,
                }
                for r in rows
            ]

    def resolve_ontology_conflict(self, conflict_id: str, *, state: str = 'resolved', resolved_node_id: str | None = None) -> bool:
        # Sample: Mark ontology conflict C-1 resolved with node N-1 in Postgres. Return True when updated.
        with self._tx() as conn:
            row = conn.execute(
                'UPDATE xeditai_ctx.ontology_conflict '
                'SET state = %s, resolved_node_id = %s::uuid, resolved_at = now() '
                'WHERE tenant_id = %s AND conflict_id = %s::uuid RETURNING conflict_id::text AS conflict_id',
                (state, resolved_node_id, self.tenant_id, conflict_id),
            ).fetchone()
            return row is not None

    def upsert_opinion(self, opinion: dict[str, Any]) -> dict[str, Any]:
        # Sample: Insert or update architecture opinion for topic "idempotency" in Postgres.
        opinion_id = str(opinion.get('opinion_id') or uuid.uuid4())
        stages = list(dict.fromkeys(str(s) for s in opinion['applicable_stages']))
        now = float(opinion.get('created_at') or time.time())
        with self._tx() as conn:
            existing = conn.execute(
                'SELECT opinion_id::text AS opinion_id FROM xeditai_ctx.architecture_opinion '
                'WHERE tenant_id = %s AND topic = %s AND title = %s LIMIT 1',
                (self.tenant_id, opinion['topic'], opinion['title']),
            ).fetchone()
            if existing is not None:
                row = conn.execute(
                    'UPDATE xeditai_ctx.architecture_opinion SET applicable_stages = %s, guidance = %s, '
                    'anti_patterns = %s, authority = %s '
                    'WHERE tenant_id = %s AND opinion_id = %s::uuid '
                    'RETURNING opinion_id::text AS opinion_id, topic, applicable_stages, title, guidance, '
                    'anti_patterns, authority, authority_source, EXTRACT(EPOCH FROM created_at) AS created_at',
                    (
                        stages,
                        opinion['guidance'],
                        opinion.get('anti_patterns'),
                        opinion.get('authority', 'advisory'),
                        self.tenant_id,
                        existing['opinion_id'],
                    ),
                ).fetchone()
            else:
                row = conn.execute(
                    'INSERT INTO xeditai_ctx.architecture_opinion '
                    '(opinion_id, tenant_id, owner_principal, topic, applicable_stages, title, guidance, '
                    'anti_patterns, authority, authority_source, created_at) '
                    'VALUES (%s::uuid, %s, %s, %s, %s, %s, %s, %s, %s, %s, to_timestamp(%s)) '
                    'RETURNING opinion_id::text AS opinion_id, topic, applicable_stages, title, guidance, '
                    'anti_patterns, authority, authority_source, EXTRACT(EPOCH FROM created_at) AS created_at',
                    (
                        opinion_id,
                        self.tenant_id,
                        self.principal_id,
                        opinion['topic'],
                        stages,
                        opinion['title'],
                        opinion['guidance'],
                        opinion.get('anti_patterns'),
                        opinion.get('authority', 'advisory'),
                        opinion.get('authority_source', 'human'),
                        now,
                    ),
                ).fetchone()
            return {
                'opinion_id': str(row['opinion_id']),
                'topic': str(row['topic']),
                'applicable_stages': [str(s) for s in (row['applicable_stages'] or [])],
                'title': str(row['title']),
                'guidance': str(row['guidance']),
                'anti_patterns': row.get('anti_patterns'),
                'authority': str(row['authority']),
                'authority_source': str(row['authority_source']),
                'created_at': _as_epoch(row['created_at']),
            }

    def list_opinions(self) -> list[dict[str, Any]]:
        # Sample: List all stored architecture opinions in Postgres ordered by authority and title.
        with self._tx() as conn:
            rows = conn.execute(
                'SELECT opinion_id::text AS opinion_id, topic, applicable_stages, title, guidance, '
                'anti_patterns, authority, authority_source, EXTRACT(EPOCH FROM created_at) AS created_at '
                'FROM xeditai_ctx.architecture_opinion WHERE tenant_id = %s '
                "ORDER BY (authority = 'pinned') DESC, title ASC",
                (self.tenant_id,),
            ).fetchall()
            return [
                {
                    'opinion_id': str(r['opinion_id']),
                    'topic': str(r['topic']),
                    'applicable_stages': [str(s) for s in (r['applicable_stages'] or [])],
                    'title': str(r['title']),
                    'guidance': str(r['guidance']),
                    'anti_patterns': r.get('anti_patterns'),
                    'authority': str(r['authority']),
                    'authority_source': str(r['authority_source']),
                    'created_at': _as_epoch(r['created_at']),
                }
                for r in rows
            ]

    def graph_related_recursive(self, canonical_name: str, *, max_hops: int = 2) -> list[dict[str, Any]]:
        # Sample: Query connected ontology nodes up to 2 hops in Postgres using WITH RECURSIVE.
        with self._tx() as conn:
            rows = conn.execute(
                'WITH RECURSIVE walk AS ('
                '  SELECT node_id, 0 AS hops, NULL::text AS via_relation '
                '  FROM xeditai_ctx.ontology_node '
                '  WHERE tenant_id = %s AND lower(canonical_name) = lower(%s) '
                '  UNION '
                '  SELECT CASE WHEN e.from_node_id = w.node_id THEN e.to_node_id ELSE e.from_node_id END, '
                '         w.hops + 1, e.relation '
                '  FROM walk w JOIN xeditai_ctx.ontology_edge e '
                '    ON e.tenant_id = %s AND (e.from_node_id = w.node_id OR e.to_node_id = w.node_id) '
                "  WHERE w.hops < %s AND e.status <> 'deprecated'"
                ') '
                'SELECT DISTINCT ON (n.node_id) n.node_id::text, n.canonical_name, n.node_type, '
                'n.definition, w.hops, w.via_relation '
                'FROM walk w JOIN xeditai_ctx.ontology_node n ON n.node_id = w.node_id '
                'WHERE w.hops > 0 ORDER BY n.node_id, w.hops ASC',
                (self.tenant_id, canonical_name, self.tenant_id, max_hops),
            ).fetchall()
            return [dict(r) for r in rows]

    def close(self) -> None:
        return None
