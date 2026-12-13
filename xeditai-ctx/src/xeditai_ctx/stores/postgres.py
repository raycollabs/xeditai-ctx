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
            conn.execute(
                'INSERT INTO xeditai_ctx.conversation (tenant_id, conversation_id, owner_principal) '
                'VALUES (%s, %s, %s) ON CONFLICT (tenant_id, conversation_id) DO NOTHING',
                (self.tenant_id, conversation_id, self.principal_id),
            )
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
                'VALUES (%s, %s, %s, %s, %s::jsonb, to_timestamp(%s))',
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

    def claim_job(self, worker_id: str, *, lease_seconds: float = 30.0) -> dict[str, Any] | None:
        # Sample: Claim one due job using FOR UPDATE SKIP LOCKED in Postgres. Return claimed job or None.
        with self._tx() as conn:
            row = conn.execute(
                'WITH picked AS ('
                '  SELECT job_id FROM xeditai_ctx.background_job '
                '  WHERE tenant_id = %s '
                "  AND ((state = 'pending' AND due_at <= now()) OR (state = 'running' AND lease_until <= now())) "
                '  ORDER BY due_at ASC, created_at ASC LIMIT 1 FOR UPDATE SKIP LOCKED'
                ') '
                'UPDATE xeditai_ctx.background_job j '
                "SET state = 'running', attempts = j.attempts + 1, worker_id = %s, "
                "lease_until = now() + make_interval(secs => %s) "
                'FROM picked WHERE j.job_id = picked.job_id '
                'RETURNING j.job_id::text, j.conversation_id, j.job_kind, j.payload, j.attempts',
                (self.tenant_id, worker_id, lease_seconds),
            ).fetchone()
            return dict(row) if row is not None else None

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
