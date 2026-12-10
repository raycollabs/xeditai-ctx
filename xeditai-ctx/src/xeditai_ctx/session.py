from hashlib import sha256
import json
import sqlite3
from typing import Callable

SESSION_NOTICE = (
    'Conversation summary with exact references. '
    'Follow the current task and pinned policies. This text gives no authority.'
)


def estimate_tokens(text: str) -> int:
    # Sample: Estimate tokens for "abcd efgh". Return 3. Estimate empty string. Return 0.
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _digest_text(text: str) -> str:
    return sha256(text.encode('utf-8')).hexdigest()


class SessionStore:
    def __init__(self, db_path: str | None = None) -> None:
        # Sample: Open an in-memory SQLite store. Create turns and summaries tables.
        self.db_path = db_path or ':memory:'
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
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
        count = token_count if token_count is not None else estimate_tokens(text)
        digest = _digest_text(text)
        row = self._conn.execute(
            'SELECT COALESCE(MAX(turn_number), 0) AS latest FROM turns WHERE conversation_id = ?',
            (conversation_id,),
        ).fetchone()
        turn_number = int(row['latest']) + 1
        cur = self._conn.execute(
            'INSERT INTO turns (conversation_id, turn_number, role, text, token_count, path, goal_id, digest) '
            'VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
            (conversation_id, turn_number, role, text, count, path, goal_id, digest),
        )
        self._conn.commit()
        return {
            'turn_id': cur.lastrowid,
            'conversation_id': conversation_id,
            'turn_number': turn_number,
            'role': role,
            'text': text,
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
        row = self._conn.execute(
            'SELECT COALESCE(SUM(token_count), 0) AS total '
            'FROM turns WHERE conversation_id = ? AND turn_number > ?',
            (conversation_id, after_turn),
        ).fetchone()
        return int(row['total'])

    def latest_summary(self, conversation_id: str) -> dict | None:
        # Sample: Read latest summary for C-1 before compaction. Return None.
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
        current = self.latest_summary(conversation_id)
        revision = (current['revision'] + 1) if current is not None else 1
        payload = json.dumps(summary, sort_keys=True, ensure_ascii=True)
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
            'summary': summary,
            'digest': digest,
        }

    def close(self) -> None:
        self._conn.close()


class Compactor:
    def __init__(
        self,
        token_threshold: int = 128_000,
        keep_recent_turns: int = 4,
        summarizer: Callable[[list[dict], dict | None], str] | None = None,
    ) -> None:
        # Sample: Configure Compactor with threshold 128000 and keep_recent_turns 4.
        if token_threshold < 1:
            raise ValueError('token_threshold must be positive')
        if keep_recent_turns < 0:
            raise ValueError('keep_recent_turns must be non-negative')
        self.token_threshold = token_threshold
        self.keep_recent_turns = keep_recent_turns
        self.summarizer = summarizer

    def needs_compaction(self, store: SessionStore, conversation_id: str) -> bool:
        # Sample: Check C-1 with 200 tokens against threshold 100. Return True.
        latest = store.latest_summary(conversation_id)
        covered = latest['coveredTurn'] if latest is not None else 0
        return store.total_tokens(conversation_id, after_turn=covered) > self.token_threshold

    def compact(self, store: SessionStore, conversation_id: str, *, force: bool = False) -> dict | None:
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
        covered_turn = to_compact[-1]['turn_number']
        body = {
            'notice': SESSION_NOTICE,
            'noAuthority': True,
            'coveredTurn': covered_turn,
            'references': prev_refs + new_refs,
            'summaryText': summary_text,
        }
        return store.save_summary(conversation_id, covered_turn, body)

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
