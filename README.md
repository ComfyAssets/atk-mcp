# ATK MCP

Let your AI assistant work with [AI Toolkit](https://github.com/ostris/ai-toolkit): look at LoRA trainings, set up a new one, and start, save, sample or stop it. You approve each plan before it runs.

ATK MCP is a local [MCP](https://modelcontextprotocol.io) server. It runs on the same computer as the AI Toolkit web UI, talks to it over loopback only, and installs no GPU packages.

**Version 0.1 is in progress.** The server starts and has six tools that only look: `get_status`, `list_jobs`, `get_job`, `list_checkpoints`, `view_samples` and `list_experiments`. The tools for new trainings do not exist yet. [PLAN.md](PLAN.md) shows the state.

`atk-mcp` serves MCP over stdio, `atk-mcp doctor` checks the installation, and `atk-mcp config CLIENT` prints how to connect a client.

## Develop

You need Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
uv run atk-mcp --version
```

The tests are synthetic. They need no AI Toolkit and no GPU.

[.env.example](.env.example) lists the settings. The settings file is `~/.config/atk-mcp/config.env` on Linux and `~/Library/Application Support/atk-mcp/config.env` on macOS.
