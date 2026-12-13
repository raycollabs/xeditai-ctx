import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from xeditai_ctx import (
    MEMORY_NOTICE,
    OPINION_NOTICE,
    BackgroundCuratorWorker,
    ContextTools,
    CrossSessionMemory,
    OntologyGraph,
    OpinionStore,
    SqliteContextStore,
)
from xeditai_ctx.cli import main as cli_main
from xeditai_ctx.mcp_server import handle


class CrossSessionMemoryTests(unittest.TestCase):
    def test_promote_search_and_human_lock_supersede(self) -> None:
        # Sample: Promote constraint in C-1, search from C-2, verify MEMORY_NOTICE, and protect human_locked memory.
        store = SqliteContextStore()
        try:
            mem = CrossSessionMemory(store)
            turns = [
                {'turn_number': 1, 'text': 'Constraint: never edit src/auth/pkce.py.', 'path': 'src/auth/pkce.py', 'digest': 'd1'},
                {'turn_number': 2, 'text': 'Fixed root cause in oauth state validation.', 'path': 'src/auth/cb.py', 'digest': 'd2'},
                {'turn_number': 3, 'text': 'Just checking status.', 'path': None, 'digest': 'd3'},
            ]
            promoted = mem.promote_from_turns('c-1', turns, topics=['auth'])
            self.assertEqual(len(promoted), 2)

            hits = mem.search_memories('pkce constraint', exclude_conversation='c-2', limit=3)
            self.assertTrue(hits)
            self.assertEqual(hits[0]['notice'], MEMORY_NOTICE)
            self.assertIn('pkce.py', hits[0]['content'])

            human = store.insert_memory_item(
                {
                    'source_conversation': 'obsidian',
                    'content': 'Human pinned rule: keep pkce invariant.',
                    'authority_source': 'human',
                    'human_locked': True,
                }
            )
            self.assertFalse(store.supersede_memory_item(human['memory_id'], promoted[0]['memory_id']))
        finally:
            store.close()


class StageOpinionTests(unittest.TestCase):
    def test_stage_filtered_opinions_and_pinned_priority(self) -> None:
        # Sample: Query "SKIP LOCKED queue" in coding stage vs deployment stage. Check stage filtering.
        store = SqliteContextStore()
        try:
            opinions = OpinionStore(store)
            opinions.add_opinion(
                {
                    'topic': 'auth',
                    'applicable_stages': ['design', 'coding'],
                    'title': 'Constant-time signature check',
                    'guidance': 'Use hmac.compare_digest for webhook and token checks.',
                    'authority': 'pinned',
                }
            )
            coding_hits = opinions.retrieve_opinions('SKIP LOCKED queue', stage='coding', topics=['concurrency'], limit=4)
            self.assertTrue(coding_hits)
            self.assertTrue(all('coding' in op['applicable_stages'] for op in coding_hits))
            self.assertEqual(coding_hits[0]['notice'], OPINION_NOTICE)

            deploy_hits = opinions.retrieve_opinions('migrations release', stage='deployment', limit=4)
            self.assertTrue(deploy_hits)
            self.assertTrue(all('deployment' in op['applicable_stages'] for op in deploy_hits))
        finally:
            store.close()


class OntologyGraphTests(unittest.TestCase):
    def test_ast_sql_turn_drafting_traversal_conflicts_and_eval_gate(self) -> None:
        # Sample: Draft ontology from Python + SQL + turns. Query 2-hop graph, path, hubs, conflict, and eval gate.
        store = SqliteContextStore()
        try:
            graph = OntologyGraph(store)
            py_files = {
                'src/auth/jwt.py': 'def verify_jwt(token):\n    return True\n',
                'src/api/orders.py': 'from src.auth.jwt import verify_jwt\nclass OrderService:\n    pass\n',
            }
            sql_files = {
                'migrations/001.sql': (
                    'CREATE TABLE app.customers (id uuid PRIMARY KEY);\n'
                    'CREATE TABLE app.orders (id uuid PRIMARY KEY, customer_id uuid REFERENCES app.customers(id));\n'
                )
            }
            graph.draft_from_python(py_files)
            graph.draft_from_sql(sql_files)
            graph.draft_from_turns([{'turn_number': 4, 'text': 'old_lock renamed to lease_lock'}])

            related = graph.graph_related('src.api.orders', max_hops=2)
            rel_names = {n['canonical_name'] for n in related}
            self.assertIn('src.auth.jwt', rel_names)
            self.assertIn('src.api.orders.OrderService', rel_names)

            path = graph.graph_path('src.api.orders.OrderService', 'src.auth.jwt', max_hops=3)
            self.assertEqual([step['node'] for step in path], ['src.api.orders.OrderService', 'src.api.orders', 'src.auth.jwt'])

            hubs = graph.graph_hubs(limit=3)
            self.assertTrue(hubs[0]['degree'] >= 2)

            graph.upsert_node(
                {
                    'node_type': 'table',
                    'canonical_name': 'app.orders',
                    'definition': 'Human verified orders definition.',
                    'authority_source': 'human',
                    'human_locked': True,
                    'status': 'verified',
                }
            )
            _node, conflict = graph.upsert_node(
                {
                    'node_type': 'table',
                    'canonical_name': 'app.orders',
                    'definition': 'Conflicting agent draft definition.',
                    'source_kind': 'conversation',
                    'status': 'draft',
                }
            )
            self.assertIsNotNone(conflict)
            self.assertEqual(len(store.list_ontology_conflicts()), 1)

            eval_res = graph.promote_if_passing(
                [
                    {'query': 'verify_jwt', 'expected': ['src.auth.jwt.verify_jwt']},
                    {'query': 'app.customers', 'expected': ['app.customers']},
                ],
                min_recall=1.0,
            )
            self.assertTrue(eval_res['passed'])
            self.assertTrue(eval_res['promoted'])
        finally:
            store.close()


class Phase3WorkerAndMCPIntegrationTests(unittest.TestCase):
    def test_worker_prefetches_cross_session_opinions_and_mcp_tools(self) -> None:
        # Sample: Promote memory in C-1, run background worker on C-2, and call extended MCP tools + ontology CLI.
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / 'app.py').write_text('def run_job():\n    return 1\n', encoding='utf-8')
            db_path = str(root / 'ctx.db')
            cases_path = root / 'cases.json'
            cases_path.write_text(json.dumps([{'query': 'run_job', 'expected': ['app.run_job']}]), encoding='utf-8')

            store = SqliteContextStore(db_path)
            mem = CrossSessionMemory(store)
            opinions = OpinionStore(store)
            ontology = OntologyGraph(store)

            store.append_turn('c-prev', 'user', 'Constraint: never edit src/ledger.py for idempotency.', path='src/ledger.py')
            mem.promote_from_turns('c-prev', store.get_turns('c-prev'), topics=['concurrency'])

            store.append_turn('c-now', 'user', 'Implement lock queue in src/ledger.py', path='src/ledger.py')
            worker = BackgroundCuratorWorker(store, memory=mem, opinions=opinions, ontology=ontology)
            worker.enqueue('c-now')
            self.assertEqual(worker.drain(), 1)

            actions = store.list_action_summaries('c-now')
            prefetched_prompt = actions[0]['prewarmed_bundle']['suffix']
            self.assertIn('[memory:constraint]', prefetched_prompt)
            self.assertIn('[opinion:', prefetched_prompt)

            tools = ContextTools(store=store, memory=mem, opinions=opinions, ontology=ontology, extended_tools=True)
            names = [item['name'] for item in tools.tool_list()]
            for expected in ('search_history', 'get_opinions', 'lookup_ontology', 'graph_related', 'graph_path', 'graph_hubs'):
                self.assertIn(expected, names)

            res = handle(
                tools,
                {
                    'jsonrpc': '2.0',
                    'id': 7,
                    'method': 'tools/call',
                    'params': {'name': 'search_history', 'arguments': {'query': 'ledger idempotency'}},
                },
            )
            self.assertFalse(res['result']['isError'])
            self.assertIn('src/ledger.py', res['result']['content'][0]['text'])
            store.close()

            self.assertEqual(cli_main(['ontology', 'draft', '--session-db', db_path, '--root', str(root)]), 0)
            self.assertEqual(cli_main(['ontology', 'eval', '--session-db', db_path, '--cases', str(cases_path)]), 0)


if __name__ == '__main__':
    unittest.main()
