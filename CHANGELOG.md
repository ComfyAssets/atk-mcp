# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions follow semantic versioning; before 1.0 a minor version may change tool inputs. No version has been published or tagged.

## [Unreleased]

### Added

- Settings from one private file, with environment variables first. A `.env` in an unrelated working folder is ignored.
- Four grants in `ATK_ENABLE`, all off by default: `train_create`, `train_start`, `train_save` and `train_stop`.
- `atk-mcp config CLIENT` prints how to connect Claude Code, Codex, Gemini CLI, OpenCode or Antigravity. It changes nothing.
- `atk-mcp --version`.
- `atk-mcp` without a command serves MCP over stdio. Tools refuse unknown arguments and wrong types.
- `get_status`: whether AI Toolkit answers, its GPUs, queues and active jobs, and the grants.
- `list_experiments`: the plans that were run, newest first.
- `atk-mcp doctor` checks the settings, the grants, the state folder, AI Toolkit, the token and the folders. It changes nothing.
