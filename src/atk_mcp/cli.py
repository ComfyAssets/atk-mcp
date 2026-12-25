"""The atk-mcp command: serves MCP over stdio, or runs one subcommand."""

import argparse
import sys

from . import client_config, config
from .config import Problem


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="atk-mcp",
        description="Serve the AI Toolkit tools to an MCP client over stdio. "
        "Without a command it waits for MCP messages on stdin.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {config.package_version()}"
    )
    config.add_option(parser)
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")
    doctor = commands.add_parser(
        "doctor",
        help="check the settings, AI Toolkit, the token and the folders",
        description="Check this installation. Starts nothing and writes nothing.",
        epilog="Exit codes: 0 no failure (warnings allowed), 2 wrong arguments, 3 settings, "
        "4 AI Toolkit not reachable, 5 token. With several failures the lowest code is used.",
        allow_abbrev=False,
    )
    # SUPPRESS: without the option here, one given before the command is kept.
    config.add_option(doctor, default=argparse.SUPPRESS)
    doctor.add_argument("--json", action="store_true", help="print one JSON object")
    connect = commands.add_parser(
        "config",
        help="print how to connect an MCP client",
        description="Print the client's own add command and the entry for its configuration "
        "file. Writes nothing. The entry holds the path of this program and of its settings "
        "file, never a token or a grant.",
        allow_abbrev=False,
    )
    connect.add_argument("client", choices=client_config.CLIENTS)
    config.add_option(connect, default=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "doctor":
        from . import doctor

        return doctor.main(args.config, args.json)
    try:
        if args.command == "config":
            client_config.main(args.client, args.config)
        else:
            config.load(args.config)
            from . import server  # slow to import, and only needed here

            server.main()
    except Problem as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
