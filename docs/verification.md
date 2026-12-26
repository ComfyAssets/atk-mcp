# What has been verified

**ATK MCP has never been used with a real AI Toolkit.** Everything below was tested offline.

- **Offline** means: automatic tests with a synthetic AI Toolkit. That is a small stand-in, written from the source of AI Toolkit 0.14.6. If we misread the source, the stand-in has the same mistake, and the tests do not notice.
- **Live** means: used with a real AI Toolkit. This is planned and has not been done.

Keep names, trigger words, paths and pictures of real people out of this page.

## Version 0.1 (2026-12-25)

| Area | Offline | Live |
|---|---|---|
| Settings, `doctor` and `atk-mcp config` | Yes | Not done |
| State, jobs, logs and loss | Yes | Not done |
| Checkpoints, also the deleted ones | Yes | Not done |
| Sample pictures | Yes, with invented pictures | Not done |
| Models and datasets | Yes, with invented ones | Not done |
| Plan a new training | Yes | Not done |
| Create and start a job | Yes | Not done |
| Save now, make samples now | Yes | Not done |
| Stop, with and without a save first | Yes | Not done |
| Lost replies, refusals, a server that ends during a run | Yes | Not done |
| Package: build, install elsewhere, start | Yes, on Linux | – |

| System | State |
|---|---|
| Linux | The offline tests pass with Python 3.11 and 3.13 |
| macOS | Not run yet. The automatic checks are set up for it and have not run |
| Windows | Untested, and not planned for 0.1 |

| Client | State |
|---|---|
| Claude Code, Codex CLI, Gemini CLI, OpenCode, Antigravity CLI | Not tested. Only the entry that `atk-mcp config` prints was checked |

## Planned live checks

Each needs the owner's approval first.

1. **Without a training:** `doctor`, `get_status`, `list_jobs`, `get_job`, `list_checkpoints` and `view_samples` on finished jobs, and one `plan_new_training` that is not run. The answers are compared with AI Toolkit's web UI. A full sample grid is opened in a real client, because it can be several MB.
2. **With one short training** on a few copied pictures: create, start, save now, stop, continue and finish. Other jobs and AI Toolkit's settings must be unchanged afterwards.
