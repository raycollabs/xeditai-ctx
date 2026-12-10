import argparse
import json
import sys

from .tools import ContextTools
from .session import SessionStore

PROTOCOL = '2024-11-05'
SERVER = {'name': 'xeditai-ctx', 'version': '0.1.0'}


def handle(tools: ContextTools, message: object) -> dict | None:
    # Sample: Send tools/list with id 2. Return 6 tools. Send notifications/initialized. Return None.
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

    def reply(result: dict) -> dict:
        return {'jsonrpc': '2.0', 'id': ident, 'result': result}

    if method == 'initialize':
        return reply({'protocolVersion': PROTOCOL, 'capabilities': {'tools': {}}, 'serverInfo': SERVER})
    if method == 'ping':
        return reply({})
    if method == 'tools/list':
        return reply({'tools': tools.tool_list()})
    if method == 'tools/call':
        if not isinstance(params.get('name'), str):
            return {'jsonrpc': '2.0', 'id': ident, 'error': {'code': -32602, 'message': 'Tool name is required'}}
        outcome = tools.call(params['name'], params.get('arguments'))
        return reply({'content': [{'type': 'text', 'text': outcome['text']}], 'isError': outcome['isError']})
    return {'jsonrpc': '2.0', 'id': ident, 'error': {'code': -32601, 'message': f'Method not found: {method}'}}


def serve(tools: ContextTools, stdin=None, stdout=None) -> None:
    # Sample: Read JSON lines from stdin and write JSON-RPC replies to stdout until EOF.
    in_stream = stdin or sys.stdin
    out_stream = stdout or sys.stdout
    for line in in_stream:
        if not line.strip():
            continue
        try:
            message = json.loads(line)
        except ValueError:
            response = {'jsonrpc': '2.0', 'id': None, 'error': {'code': -32700, 'message': 'Parse error'}}
        else:
            response = handle(tools, message)
        if response is not None:
            out_stream.write(json.dumps(response) + '\n')
            out_stream.flush()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--session-db')
    options = parser.parse_args()
    serve(ContextTools(store=SessionStore(options.session_db)))


if __name__ == '__main__':
    main()
