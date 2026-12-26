# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions follow semantic versioning; before 1.0 a minor version may change tool inputs. The README pins each version to a commit. Releases are tagged from 0.4.1 on; there is no package on a public index.

## [0.4.1] - 2026-12-26

### Changed

- ATK MCP is now under the MIT License. No tool changed.

## [0.4.0] - 2026-12-25

### Added

- `check_captions`: counts what the captions of a dataset say, as AI Toolkit's trainer reads them: missing and broken files, where the trigger is, identical captions and length. The text and the most common words come only when asked for.
- `plan_caption_edit`: plans a change of captions: replace, add, remove a term, or set new texts. It guards the trigger and is refused while a job uses the dataset. Running it copies all captions first, writes each file in one step and checks all of them at the end.
- `plan_caption_restore`: plans to undo a caption run, byte for byte. Later edits are not replaced unless `force` is given.
- The grant `captions` in `ATK_ENABLE`, off by default. `run_experiment` needs it for both plans.

## [0.3.0] - 2026-12-25

### Added

- `compare_jobs`: compares two trainings on the samples they already made. It pairs only the same prompts with the same sample settings and conditioning pictures, scores both jobs against the same training pictures, and lists the settings that differ between the two configs. It needs the optional set-up of `score_samples`.

### Changed

- `score_samples` no longer names its argument in the message that asks for a dataset, because `compare_jobs` gives the same message.

## [0.2.0] - 2026-12-25

### Added

- `score_samples`: likeness scores for a job's samples against its training pictures, with bleed, separation and the leading steps. It is optional: a helper runs KikoTools' own scoring code with another Python, on the CPU. ATK MCP installs no face packages and downloads no models.
- The settings `ATK_SCORE_PYTHON`, `ATK_SCORE_SOURCE` and `ATK_SCORE_MODELS`, and a line for them in `doctor` that never fails.

## [0.1.0] - 2026-12-25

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
- First live checks with a real AI Toolkit 0.14.6 on Linux, with short and full trainings, and with Claude Code and Codex as clients. `docs/verification.md` has the results.
- `scripts/run_tests.py` runs the tests in parallel. `scripts/check_package.py` builds the package, checks its files, installs it outside the checkout and starts it.

### Changed

- Plan and experiment handles have 24 characters after the hyphen instead of 32. A client's secret filter took the long ones for keys. **Plans and run records from before this change are not kept:** `run_experiment` and `get_experiment` refuse their handles, though `list_experiments` can still list old runs.
- `plan_new_training` names its starting point and its dataset, gives the steps of the expected saves and samples (`save_steps`, `sample_steps`), and says in `notes` why `max_step_saves_to_keep` changes.
- `plan_new_training` warns when the run ends before its first scheduled save, when it has no samples between the first and the last ones, and when it starts from a preset, whose default memory settings may not fit the GPU.
- An argument error names the argument. It never repeats the value.

### Fixed

- A job's name is shown only when it is a plain folder name. A name with a path in it is `null`, and a message about what blocks a start uses the job's code instead.
- An unknown plan handle no longer asks to refresh a listing that does not exist. It asks for a new plan.
- `list_checkpoints` shows the step of the final file, from the file's own metadata.

- `list_jobs`, `get_job` and `get_status` take `total_steps` from the job's config. A job that was extended and resumed showed its old number.
