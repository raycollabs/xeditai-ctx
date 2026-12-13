import argparse
import json
import sys
from dataclasses import dataclass
from typing import Any

from .actions import ActionLedger
from .memory import CrossSessionMemory
from .ontology import OntologyGraph
from .opinions import OpinionStore
from .stores import add_store_arguments, open_context_store
from .tools import ContextTools
from .trajectory import StagePredictor

PROTOCOL = '2024-11-05'
SERVER = {'name': 'xeditai-ctx', 'version': '0.2.0'}
MUTATING_TOOLS = frozenset({'compact_session', 'pre_compact'})


@dataclass(frozen=True)
class AuthScope:
    tenant_id: str = 'default'
    principal_id: str = 'default'
    role: str = 'editor'


def handle(
    tools: ContextTools,
    message: object,
    *,
    auth: AuthScope | None = None,
) -> dict[str, Any] | None:
    # Sample: Send tools/list with id 2. Return tool list. Send compact_session as viewer. Return -32003 error.
    if not isinstance(message, dict) or message.get('jsonrpc') != '2.0' or not isinstance(message.get('method'), str):
        return {
            'jsonrpc': '2.0',
            'id': (message or {}).get('id') if isinstance(message, dict) else None,
            'error': {'code': -32600, 'message': 'Invalid request'},
        }
    method = message['method']
    ident = message.get('id')
    params = message.get('params') or {}
    if 'id' not in message:
        return None

    def reply(result: dict[str, Any]) -> dict[str, Any]:
        return {'jsonrpc': '2.0', 'id': ident, 'result': result}

    if method == 'initialize':
        return reply({'protocolVersion': PROTOCOL, 'capabilities': {'tools': {}}, 'serverInfo': SERVER})
    if method == 'ping':
        return reply({})
    if method == 'tools/list':
        listed = tools.tool_list()
        if auth is not None and auth.role == 'viewer':
            listed = [item for item in listed if item['name'] not in MUTATING_TOOLS]
        return reply({'tools': listed})
    if method == 'tools/call':
        tool_name = params.get('name')
        if not isinstance(tool_name, str):
            return {'jsonrpc': '2.0', 'id': ident, 'error': {'code': -32602, 'message': 'Tool name is required'}}
        if auth is not None and auth.role == 'viewer' and tool_name in MUTATING_TOOLS:
            return {
                'jsonrpc': '2.0',
                'id': ident,
                'error': {'code': -32003, 'message': f'Permission denied for role viewer: {tool_name}'},
            }
        outcome = tools.call(tool_name, params.get('arguments'))
        return reply({'content': [{'type': 'text', 'text': outcome['text']}], 'isError': outcome['isError']})
    return {'jsonrpc': '2.0', 'id': ident, 'error': {'code': -32601, 'message': f'Method not found: {method}'}}


def serve(tools: ContextTools, stdin: Any = None, stdout: Any = None, *, auth: AuthScope | None = None) -> None:
    # Sample: Read JSON lines from stdin and write JSON-RPC replies to stdout until EOF.
    in_stream = stdin or sys.stdin
    out_stream = stdout or sys.stdout
    for line in in_stream:
        if not line.strip():
            continue
        response: dict[str, Any] | None
        try:
            message = json.loads(line)
        except ValueError:
            response = {'jsonrpc': '2.0', 'id': None, 'error': {'code': -32700, 'message': 'Parse error'}}
        else:
            response = handle(tools, message, auth=auth)
        if response is not None:
            out_stream.write(json.dumps(response) + '\n')
            out_stream.flush()


def main(argv: list[str] | None = None) -> None:
    # Sample: Run "xeditai-ctx mcp --session-db ctx.db --role editor --extended-tools" with Phase 3 tools wired.
    parser = argparse.ArgumentParser(prog='xeditai-ctx mcp')
    add_store_arguments(parser)
    parser.add_argument('--role', default='editor', choices=['viewer', 'editor', 'admin'])
    parser.add_argument('--extended-tools', action='store_true')
    options = parser.parse_args(argv)
    auth = AuthScope(
        tenant_id=options.tenant_id,
        principal_id=options.principal_id,
        role=options.role,
    )
    store = open_context_store(
        options.session_db,
        pg_dsn=options.pg_dsn,
        tenant_id=options.tenant_id,
        principal_id=options.principal_id,
    )
    try:
        tools = ContextTools(
            store=store,
            action_ledger=ActionLedger(store),
            stage_predictor=StagePredictor(),
            memory=CrossSessionMemory(store),
            opinions=OpinionStore(store, seed_defaults=(options.role != 'viewer')),
            ontology=OntologyGraph(store),
            extended_tools=options.extended_tools,
        )
        serve(tools, auth=auth)
    finally:
        store.close()


if __name__ == '__main__':
    main()
