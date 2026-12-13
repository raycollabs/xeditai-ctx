import argparse
import json
import sys
from pathlib import Path

from . import mcp_server, proxy
from .memory import CrossSessionMemory
from .ontology import OntologyGraph
from .opinions import OpinionStore
from .stores import ContextStore, add_store_arguments, open_context_store
from .tools import ContextTools
from .vault_sync import ObsidianVaultSync
from .worker import BackgroundCuratorWorker


def _require_store(parser: argparse.ArgumentParser, args: argparse.Namespace) -> ContextStore:
    if not args.session_db and not args.pg_dsn:
        parser.error('one of --session-db or --pg-dsn is required')
    return open_context_store(
        args.session_db,
        pg_dsn=args.pg_dsn,
        tenant_id=args.tenant_id,
        principal_id=args.principal_id,
    )


def _run_worker(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog='xeditai-ctx worker')
    add_store_arguments(parser)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args(argv)
    store = _require_store(parser, args)
    worker = BackgroundCuratorWorker(
        store,
        memory=CrossSessionMemory(store),
        opinions=OpinionStore(store),
        ontology=OntologyGraph(store),
    )
    try:
        if args.once:
            processed = worker.drain()
            print(json.dumps({'processed': processed}))
        else:
            worker.start()
            try:
                while True:
                    worker.drain(limit=50)
            except KeyboardInterrupt:
                pass
            finally:
                worker.stop()
    finally:
        store.close()
    return 0


def _run_pre_compact(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog='xeditai-ctx pre-compact')
    add_store_arguments(parser)
    parser.add_argument('--conversation-id', required=True)
    parser.add_argument('--no-force', action='store_true')
    args = parser.parse_args(argv)
    store = _require_store(parser, args)
    try:
        tools = ContextTools(
            store=store,
            memory=CrossSessionMemory(store),
            opinions=OpinionStore(store),
            ontology=OntologyGraph(store),
        )
        out = tools.pre_compact(args.conversation_id, force=not args.no_force)
        print(json.dumps(out, sort_keys=True, ensure_ascii=True))
    finally:
        store.close()
    return 0


def _read_workspace_files(root: Path) -> dict[str, str]:
    loaded: dict[str, str] = {}
    for ext in ('*.py', '*.sql'):
        for path in root.rglob(ext):
            if any(part in {'.git', '.venv', '__pycache__', 'node_modules'} for part in path.parts):
                continue
            try:
                loaded[path.relative_to(root).as_posix()] = path.read_text(encoding='utf-8')
            except (OSError, UnicodeDecodeError):
                continue
    return loaded


def _run_ontology(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog='xeditai-ctx ontology')
    sub = parser.add_subparsers(dest='action', required=True)

    p_draft = sub.add_parser('draft')
    add_store_arguments(p_draft)
    p_draft.add_argument('--root', required=True)

    p_verify = sub.add_parser('verify')
    add_store_arguments(p_verify)
    p_verify.add_argument('--name', required=True)

    p_conflicts = sub.add_parser('conflicts')
    add_store_arguments(p_conflicts)

    p_eval = sub.add_parser('eval')
    add_store_arguments(p_eval)
    p_eval.add_argument('--cases', required=True)
    p_eval.add_argument('--min-recall', type=float, default=0.8)

    args = parser.parse_args(argv)
    store = _require_store(parser, args)
    graph = OntologyGraph(store)
    try:
        if args.action == 'draft':
            files = _read_workspace_files(Path(args.root))
            py_res = graph.draft_from_python(files)
            sql_res = graph.draft_from_sql(files)
            out = {
                'draftedNodes': len(py_res['nodes']) + len(sql_res['nodes']),
                'conflicts': len(py_res['conflicts']) + len(sql_res['conflicts']),
            }
            print(json.dumps(out, sort_keys=True))
            return 0
        if args.action == 'verify':
            node = graph.verify_node(args.name)
            if node is None:
                print(json.dumps({'verified': False, 'error': f'Not found: {args.name}'}))
                return 1
            print(json.dumps({'verified': True, 'node': node}, sort_keys=True))
            return 0
        if args.action == 'conflicts':
            print(json.dumps({'conflicts': store.list_ontology_conflicts()}, sort_keys=True))
            return 0
        cases = json.loads(Path(args.cases).read_text(encoding='utf-8'))
        res = graph.promote_if_passing(cases, min_recall=args.min_recall)
        print(json.dumps(res, sort_keys=True))
        return 0 if res['passed'] else 1
    finally:
        store.close()


def _run_vault_sync(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog='xeditai-ctx vault-sync')
    add_store_arguments(parser)
    parser.add_argument('--vault-dir', required=True)
    args = parser.parse_args(argv)
    store = _require_store(parser, args)
    try:
        out = ObsidianVaultSync(store, args.vault_dir).sync_vault()
        print(json.dumps(out, sort_keys=True))
        return 0
    finally:
        store.close()


def main(argv: list[str] | None = None) -> int:
    # Sample: Run "xeditai-ctx mcp", "xeditai-ctx proxy", "xeditai-ctx worker", "xeditai-ctx pre-compact", "ontology", or "vault-sync".
    args = list(sys.argv[1:] if argv is None else argv)
    cmd = args[0] if args else 'mcp'
    rest = args[1:] if args else []
    if cmd == 'mcp':
        mcp_server.main(rest)
        return 0
    if cmd == 'proxy':
        proxy.main(rest)
        return 0
    if cmd == 'worker':
        return _run_worker(rest)
    if cmd == 'pre-compact':
        return _run_pre_compact(rest)
    if cmd == 'ontology':
        return _run_ontology(rest)
    if cmd == 'vault-sync':
        return _run_vault_sync(rest)
    print('Usage: xeditai-ctx [mcp|proxy|worker|pre-compact|ontology|vault-sync] [options]', file=sys.stderr)
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
