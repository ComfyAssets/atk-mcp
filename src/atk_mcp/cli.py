"""The atk-mcp command."""

import argparse
import sys

from . import client_config, config
from .config import Problem


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="atk-mcp",
        description="Connect an MCP client to a running AI Toolkit.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {config.package_version()}"
    )
    config.add_option(parser)
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")
    connect = commands.add_parser(
        "config",
        help="print how to connect an MCP client",
        description="Print the client's own add command and the entry for its configuration "
        "file. Writes nothing. The entry holds the path of this program and of its settings "
        "file, never a token or a grant.",
        allow_abbrev=False,
    )
    connect.add_argument("client", choices=client_config.CLIENTS)
    # SUPPRESS: without the option here, one given before the command is kept.
    config.add_option(connect, default=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help(sys.stderr)
        return 2
    try:
        client_config.main(args.client, args.config)
    except Problem as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
