import sys

from . import mcp_server, proxy


def main(argv: list[str] | None = None) -> int:
    # Sample: Run "xeditai-ctx mcp" or "xeditai-ctx proxy --dry-run". Print usage on unknown command.
    args = list(sys.argv[1:] if argv is None else argv)
    cmd = args[0] if args else 'mcp'
    rest = args[1:] if args else []
    if cmd == 'mcp':
        mcp_server.main()
        return 0
    if cmd == 'proxy':
        proxy.main(rest)
        return 0
    print('Usage: xeditai-ctx [mcp|proxy] [options]', file=sys.stderr)
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
