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
- `list_jobs`: jobs with state, model family and progress, and whether the process still runs.
- `get_job`: one job's recipe, counts of log events and the loss trend. Prompts and other private text come only when asked for.
- `list_checkpoints`: the checkpoint files that still exist, and the steps that were deleted.
- `view_samples`: sample pictures in one grid, by step and prompt. Prompt text comes only when asked for.
- `list_models`: the models of AI Toolkit's form for a new job, and which of them a plan can use.
- `list_datasets`: the datasets by name, with the number of pictures.
- `plan_new_training`: a checked plan for a new training, from an old job's recipe or a model preset. It is stored for 15 minutes and sends nothing.
- `plan_job_action`: a checked plan to start, save, sample or stop an existing job. It says where a start continues, what blocks it, and how many steps a stop without a save loses.
- `run_experiment`: runs one plan once, if its grant is on and nothing changed since the plan. A request is never sent twice; a lost reply is `unknown`. A stop saves first unless the plan says otherwise.
- `get_experiment`: the state of a plan that was run, and which requests were sent.
- `list_experiments`: the plans that were run, newest first.
- `atk-mcp doctor` checks the settings, the grants, the state folder, AI Toolkit, the token and the folders. It changes nothing.
- Documentation: a quick start, an installation guide, a client guide, a tool reference and a page that says what was verified.
- First live checks with a real AI Toolkit 0.14.6 on Linux, with one short training. `docs/verification.md` has the results.
- `scripts/run_tests.py` runs the tests in parallel. `scripts/check_package.py` builds the package, checks its files, installs it outside the checkout and starts it.

### Fixed

- `list_jobs`, `get_job` and `get_status` take `total_steps` from the job's config. A job that was extended and resumed showed its old number.
