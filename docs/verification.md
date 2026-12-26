# What has been verified

ATK MCP was used with one real AI Toolkit on 2026-12-25: first only to look, then for one short training. Everything else was tested offline.

- **Offline** means: automatic tests with a synthetic AI Toolkit. That is a small stand-in, written from the source of AI Toolkit 0.14.6. If we misread the source, the stand-in has the same mistake, and the tests do not notice.
- **Live** means: used with a real AI Toolkit. So far that was AI Toolkit 0.14.6 (commit 6eb28f0) on Linux with one GPU. The tools were called inside one Python process, not over stdio from an AI client.

Keep names, trigger words, paths and pictures of real people out of this page.

## Version 0.1 (2026-12-25)

| Area | Offline | Live |
|---|---|---|
| Settings, `doctor` and `atk-mcp config` | Yes | `doctor` only |
| State, jobs, logs and loss | Yes | Yes. One bug found, see below |
| Checkpoints, also the deleted ones | Yes | Yes |
| Sample pictures | Yes, with invented pictures | Yes. One of the ten grids was checked by eye |
| Models and datasets | Yes, with invented ones | Both lists answered |
| Plan a new training | Yes | Yes, from an old job and from a preset |
| Create and start a job | Yes | Yes, one job from an old job's recipe |
| Save now, make samples now | Yes | Yes, once each |
| Stop, with and without a save first | Yes | Only with a save first |
| Lost replies, refusals, a server that ends during a run | Yes | Only `run_experiment` without a plan was refused; the rest is not done |
| Package: build, install elsewhere, start | Yes, on Linux | – |

| System | State |
|---|---|
| Linux | The offline tests pass with Python 3.11 and 3.13 |
| macOS | Not run yet. The automatic checks are set up for it and have not run |
| Windows | Untested, and not planned for 0.1 |

| Client | State |
|---|---|
| Claude Code, Codex CLI, Gemini CLI, OpenCode, Antigravity CLI | Not tested. Only the entry that `atk-mcp config` prints was checked |

## Live check without a training (2026-12-25)

AI Toolkit's web UI was started for this check. Its queue was off and nothing waited.

| Tool | Result |
|---|---|
| `doctor` | Ready |
| `get_status` | One GPU and one queue, not running, nothing waiting. The same as in the web UI |
| `list_jobs` | 11 jobs of four model families: 9 completed, 2 stopped. State and step were equal to the web UI's records for all 11. `total_steps` was wrong for one job |
| `get_job` | Recipe, log counts and loss were read for all 11, without errors |
| `list_checkpoints` | The step files were equal to the files on disk for all 10 jobs that have a folder, and the final file was found where it exists. One job never ran: it has no folder and no log, and the answer says so. One job showed four deleted steps, which fits its settings |
| `view_samples` | A grid for each of the 10 jobs with samples, with step 0 as the baseline. One grid was checked by eye and was laid out right. `matched` was unknown for all, as expected. The job without samples gave the message that there are no still pictures |
| `list_models`, `list_datasets` | Both answered. Audio presets are listed as not plannable |
| `plan_new_training` | One plan from an old job and one from a preset. Neither was run, and the web UI still had 11 jobs |
| `run_experiment` | Refused without a plan |

**The bug:** a job that was extended and resumed showed its old `total_steps`. The web UI's record keeps the old number, while the trainer follows the job's config. ATK MCP now takes the number from the config. This was fixed after the check and tested only offline.

The grids were PNG files of 2.0 to 3.8 MB. No real client has opened one yet.

## Live check with one short training (2026-12-25)

A new dataset of six drawn shapes, without photos. A new job with the recipe of a finished job: 60 steps, a save every 20, samples of 512 px.

| Step | Result |
|---|---|
| Create | One request. The job was created and not started. Running the same plan again sent nothing new |
| Start | Both requests were confirmed and the job ran. Loading the model took about 8 minutes before step 1 |
| Stop, with a save first | Sent at step 28. The save was confirmed at step 30 by the trainer's log line, then the job was stopped. The process was gone and the GPU memory was free again |
| Continue | The plan said that it would resume from step 30, and the trainer continued from 30 |
| Save now | Sent at step 34, confirmed at step 35 |
| Make samples now | Accepted. The pictures appeared at step 39 |
| Finish | The run ended at step 60 with the final file. The step files 20, 30, 35 and 40 were all kept, as the plan keeps 4. None was deleted |

- `list_experiments` shows all six actions as `complete`.
- The 11 older jobs were byte for byte the same in the web UI's job list before and after. AI Toolkit's settings were not compared.

## Not tested live

- A lost reply.
- A busy queue with somebody else's job.
- A stopped job whose process still lives.
- A job or file that is edited after the plan.
- A save whose `optimizer.pt` fails.
- A stop without a save first.
- A training from a model preset. It was only planned.
- A real AI client, and stdio with a real AI Toolkit.
- macOS.
