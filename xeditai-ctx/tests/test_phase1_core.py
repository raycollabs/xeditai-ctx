import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from xeditai_ctx import (
    SESSION_NOTICE,
    Compactor,
    SqliteContextStore,
    contains_secret,
    redact_secrets,
)
from xeditai_ctx.compaction import choose_merge, compose_head, top_nodes


class SanitizerSecretTests(unittest.TestCase):
    def test_contains_and_redact_secrets(self) -> None:
        # Sample: Pass nested payload with api_key and sk- token. Redact both and keep non-secret fields intact.
        payload = {
            'api_key': 'secret-1',
            'nested': [{'password': 'pw'}, {'note': 'use sk-1234567890abcdef and Bearer token_1234567890'}],
            'safe': 'hello world',
        }
        self.assertTrue(contains_secret(payload))
        cleaned = redact_secrets(payload)
        self.assertEqual(cleaned['api_key'], '[REDACTED]')
        self.assertEqual(cleaned['nested'][0]['password'], '[REDACTED]')
        self.assertNotIn('sk-1234567890abcdef', cleaned['nested'][1]['note'])
        self.assertNotIn('token_1234567890', cleaned['nested'][1]['note'])
        self.assertEqual(cleaned['safe'], 'hello world')
        self.assertFalse(contains_secret(cleaned))

    def test_sqlite_redact_on_write(self) -> None:
        # Sample: Append turn containing nvapi- token with redact_on_write=True. Confirm token is redacted in DB.
        store = SqliteContextStore(redact_on_write=True)
        try:
            saved = store.append_turn('c-sec', 'user', 'key is nvapi-1234567890abcdef')
            self.assertNotIn('nvapi-1234567890abcdef', saved['text'])
            self.assertIn('[REDACTED]', saved['text'])
        finally:
            store.close()


class TreeCompactionTests(unittest.TestCase):
    def test_top_nodes_compose_head_and_choose_merge(self) -> None:
        # Sample: Hold 4 adjacent level-0 nodes. Choose merge of 4, compose head, and verify refs union.
        nodes = [
            {
                'level': 0,
                'first': i * 12 + 1,
                'last': (i + 1) * 12,
                'body': {
                    'goal': f'goal-{i}',
                    'decisions': [f'dec-{i}'],
                    'corrections': [],
                    'openQuestions': [],
                    'nextAction': f'next-{i}',
                    'sourceTurns': [i * 12 + 1],
                    'refs': [{'turn_number': i * 12 + 1, 'digest': f'd-{i}'}],
                },
            }
            for i in range(4)
        ]
        merge = choose_merge(nodes)
        self.assertIsNotNone(merge)
        self.assertEqual(len(merge), 4)
        head = compose_head(merge)
        self.assertEqual(head['nextAction'], 'next-3')
        self.assertEqual(len(head['refs']), 4)

        with_parent = [*nodes, {'level': 1, 'first': 1, 'last': 48, 'body': head}]
        self.assertEqual(len(top_nodes(with_parent)), 1)

    def test_128k_tree_compaction_preserves_constraints_and_refs(self) -> None:
        # Sample: Append 52 turns above 128000 tokens with 2 constraints. Run compact_tree and verify level-1 merge.
        store = SqliteContextStore()
        try:
            chunk = 'z' * 12000
            for idx in range(1, 53):
                prefix = 'Constraint: never edit src/auth/pkce.py.\n' if idx in (5, 29) else ''
                store.append_turn(
                    'c-tree',
                    'user' if idx % 2 else 'assistant',
                    f'{prefix}step {idx} {chunk}',
                    path=f'src/m{idx}.py',
                    goal_id='reqA',
                )
            self.assertGreater(store.total_tokens('c-tree'), 128_000)

            compactor = Compactor(token_threshold=128_000, keep_recent_turns=4, segment_size=12)
            res = compactor.compact_tree(store, 'c-tree')
            self.assertIsNotNone(res)
            self.assertEqual(res['coveredTurn'], 48)
            self.assertEqual(res['topNodes'], 1)
            self.assertEqual(res['summary']['notice'], SESSION_NOTICE)
            self.assertEqual(len(res['summary']['references']), 48)
            self.assertIn('Constraint: never edit src/auth/pkce.py.', res['treeHead']['decisions'])

            nodes = store.list_nodes('c-tree')
            self.assertTrue(any(n['level'] == 1 and n['first'] == 1 and n['last'] == 48 for n in nodes))
        finally:
            store.close()


class CrossConversationSearchTests(unittest.TestCase):
    def test_search_turns_across_and_within_conversations(self) -> None:
        # Sample: Append turns to c-1 and c-2. Search "jwt refresh" globally and scoped to c-1.
        store = SqliteContextStore()
        try:
            store.append_turn('c-1', 'user', 'Fix jwt refresh rotation in auth.py')
            store.append_turn('c-2', 'user', 'Fix jwt refresh cookie expiry')
            store.append_turn('c-2', 'user', 'Unrelated css update')

            global_hits = store.search_turns('jwt refresh', limit=5)
            self.assertEqual(len(global_hits), 2)
            self.assertEqual({h['conversation_id'] for h in global_hits}, {'c-1', 'c-2'})

            scoped_hits = store.search_turns('jwt refresh', conversation_id='c-1', limit=5)
            self.assertEqual(len(scoped_hits), 1)
            self.assertEqual(scoped_hits[0]['conversation_id'], 'c-1')
        finally:
            store.close()


class MigrationLayoutTests(unittest.TestCase):
    def test_postgres_migrations_present(self) -> None:
        # Sample: Check all 4 Postgres migration files exist in migrations/postgres.
        mig_dir = Path(__file__).resolve().parents[2] / 'migrations' / 'postgres'
        expected = [
            '0001_core_sessions.sql',
            '0002_actions_and_memory.sql',
            '0003_ontology_and_opinions.sql',
            '0004_background_jobs_and_rls.sql',
        ]
        for name in expected:
            self.assertTrue((mig_dir / name).is_file(), f'Missing {name}')


if __name__ == '__main__':
    unittest.main()
