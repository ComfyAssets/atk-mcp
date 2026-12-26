# What has been verified

ATK MCP was used with one real AI Toolkit on 2026-12-25: first only to look, then for trainings, and then from two real AI clients. Everything else was tested offline.

- **Offline** means: automatic tests with a synthetic AI Toolkit. That is a small stand-in, written from the source of AI Toolkit 0.14.6. If we misread the source, the stand-in has the same mistake, and the tests do not notice.
- **Live** means: used with a real AI Toolkit. So far that was AI Toolkit 0.14.6 (commit 6eb28f0) on Linux with one GPU. Except in the [tests with two real clients](#tests-with-two-real-clients-2026-12-25), the tools were called inside one Python process, not over stdio from an AI client.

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
| Create and start a job | Yes | Yes, from an old job's recipe and from a preset. With its default memory settings the preset's training ran out of GPU memory; with cached text embeddings it finished, see below |
| Save now, make samples now | Yes | Yes, once each |
| Stop, with and without a save first | Yes | Only with a save first |
| Lost replies, refusals, a server that ends during a run | Yes | Refusals: `run_experiment` without a plan and without a grant, a start while another job ran or waited, a plan after its job was edited, and wrong arguments. The rest is not done |
| Package: build, install elsewhere, start | Yes, on Linux | – |

| System | State |
|---|---|
| Linux | The offline tests pass with Python 3.11 and 3.13 |
| macOS | Not run yet. The automatic checks are set up for it and have not run |
| Windows | Untested, and not planned for 0.1 |

| Client | State |
|---|---|
| Claude Code | Used live for one session: the read tools, pictures and planning. The refusal without a grant could not be tested there |
| Codex CLI | Used live for one session: the read tools, pictures, planning and the refusal without a grant |
| Gemini CLI, OpenCode, Antigravity CLI | Not tested. Only the entry that `atk-mcp config` prints was checked |

## After version 0.1

| Area | Offline | Live |
|---|---|---|
| `score_samples` | Yes, with a stand-in for the helper, and the real helper with stand-ins for KikoTools and its packages | Once, on one finished job: see below |
| `check_captions`, `plan_caption_edit`, `plan_caption_restore` | Yes, with invented captions in temporary folders | Once, on copies of a real dataset: see below |
| `compare_jobs` | Yes, with a stand-in for the helper | Once, on a finished job and one still running: see below |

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

The grids were PNG files of 2.0 to 3.8 MB.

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

## More live checks the same day (2026-12-25)

A second short training on six copied training pictures with their captions, and then one full training. Both used the recipe of a finished job.

| Step | Result |
|---|---|
| Stop without a save first | The plan said that 7 steps would be lost: the job was at step 27 and the last save was at 20. After the stop the job stood at step 20 and the process was gone |
| Continue | The plan said that it would resume from step 20. The trainer continued from 20 and finished at step 60 with the final file |
| Start while another job runs | A start of a second job on the same GPU answered `busy`, named the running job and sent nothing. Its plan stayed usable |
| A full training | 65 captioned pictures, 3000 steps, a save every 250: created by one plan and started by another, after the GPU was free. It ran for about 94 minutes and finished. The 11 scheduled step files and the final file were on disk, none deleted, and the log showed no error |
| Read tools on the full training | `get_job`, `list_checkpoints` and `view_samples` answered during and after the run. Two sample grids of 20 pictures were made from it |

The two test jobs and their datasets were deleted afterwards, in the web UI's own way and with the owner's OK. ATK MCP has no tool that deletes.

## Tests with two real clients (2026-12-25)

Claude Code and Codex each had the server connected over stdio for one session. No client settings were changed. Each did nine checks with the real AI Toolkit while a training ran.

| Check | Result |
|---|---|
| Tool list | Both clients listed all twelve tools |
| `get_status`, `list_jobs`, `get_job`, `list_checkpoints`, `list_models`, `list_datasets`, `list_experiments` | All answered, in both clients |
| `view_samples` | Delivered a picture with 16 cells and one with 20 cells. Both clients could see them |
| `plan_new_training` | Both clients understood the plan |
| Unknown arguments | Refused, in both clients |
| `limit` as text | Refused in Codex. Claude Code turned `"5"` into a number before it sent it |
| `run_experiment` without a grant | Refused in Codex, and the text named `train_create`. Not tested in Claude Code: a secret filter on that machine replaced the plan's handle, so the plan could not be run |

**What was fixed afterwards, tested only offline:** plan and experiment handles are shorter, so that they look like the job handles, which came through the filter. Argument errors name the argument. A plan names what it starts from, lists the steps of its saves and samples, and warns when the run is too short for them. The final checkpoint shows its step.

## Other live checks that day (2026-12-25)

| Check | Result |
|---|---|
| Start while another job waited in a queue that was not running | Refused as `busy` |
| Run a plan after its job was edited in the web UI's own way | Refused |
| A training from a model preset | Created and started through plans. The trainer accepted the config and trained 5 steps, then ran out of GPU memory. A preset has AI Toolkit's default memory settings: here the text embeddings were not cached, unlike in the owner's finished job of the same model |
| The read tools on that failed job | Right: the state `error`, the out-of-memory lines and one traceback were counted |
| The same preset with `train.cache_text_embeddings` set to true | Created and started through plans. It finished its 20 steps, with the step file at 10 and the final file. The log showed no error |

Plans from a preset now warn about the memory settings. This was tested only offline.

## Likeness scores, live (2026-12-25)

`score_samples` ran on one finished job of 3000 steps with the real KikoTools scoring code and the real face models, through ComfyUI's Python on the CPU.

- 52 sample pictures (13 steps, 4 prompts) against 24 training pictures took 33 seconds. Every picture and every reference had a face.
- Step 0, before training, scored near 0 for likeness and bleed. Later steps scored between 40 and 60 for likeness, below the references' own median of about 65.
- The step with the highest likeness was the one the owner had picked by eye from the sample grid.
- Bleed was above the match line at most steps, which also fits what the grid shows.
- A second run after the review fixes gave the same numbers.

Not checked: the numbers against the ComfyUI node on the same pictures, a job without a trigger, pictures without a face, more than 120 pictures, and the time limit on a real run.

## Comparing two jobs, live (2026-12-25)

`compare_jobs` ran on a finished job of 3000 steps and a second job that was still training. The second job has the same dataset, recipe, prompts and seeds, and one changed setting.

- All four prompts were matched, the sample settings were equal, and exactly one recipe difference was listed, by its setting name.
- At step 0, before any training, all four pairs scored exactly the same in both jobs. That is the proof that the pictures are made the same way in both.
- The call took 38 seconds on the CPU while the GPU was training.
- This run found one fault: the verdict named winners from step 0 of the running job against the last step of the finished one. Fixed, by a synthetic test only.

Two finished jobs were compared the next day, see below.

## Caption tools, live (2026-12-25)

On copies of a real dataset of 65 captioned pictures, inside AI Toolkit's datasets folder.

- `check_captions`: 65 pictures, 65 with text, the trigger first in all, no identical captions. The counts matched a separate count of the files.
- An edit of the folder that a running training used was refused at the plan, and named the job. No file changed.
- `plan_caption_edit` with `add` after the trigger, on a fresh copy without caches: 65 captions planned, 65 written, each checked. Running the same plan again wrote nothing.
- `plan_caption_restore`: every caption came back byte for byte, compared by SHA-256.
- The same edit was then made again, and that copy became the dataset of a further training.

On 2026-12-26, on a scratch copy of ten captioned pictures:

- `replace` changed a phrase in all ten captions, and `remove_term` then removed the new phrase from all ten.
- A restore of the first edit was refused while the second edit was in place, and named the pictures.
- Restoring the second edit and then the first brought every caption back byte for byte, compared by SHA-256.

Not checked live: `set`, a crash in the middle, a folder with the trainer's caches, and a training started in the web UI while captions are written.

## Three trainings compared, live (2026-12-26)

Three finished trainings of 3000 steps on the same pictures, with the same recipe, prompts and seeds. The second has one changed setting (output preservation switched on). The third has changed captions: a class word added after the trigger with `plan_caption_edit`.

- Both further trainings were started through the server, the third by a plan that waited until the GPU was free. Both finished with every scheduled checkpoint and no errors.
- `compare_jobs` on two finished jobs: four prompts matched, equal sample settings, and step 0 scored exactly the same in all three jobs.
- Second against first: exactly one recipe difference was listed, and `one_recorded_difference` was true. Bleed was 38 to 54 in the first job at most steps and between -4 and 7 in the second from step 500 on. Likeness at the best step was 67.6 against 59.5. The pictures agree: the prompts without the trigger show other people.
- Third against first: the only listed difference was the dataset folder, and the jobs' datasets were reported as different folders. Bleed was about 7 points lower on average over the shared steps, likeness about equal.
- Third against second: two differences listed, `one_recorded_difference` false, and the second job named better on likeness, bleed and separation.
- `score_samples` named step 2500 as the lead in the second job. The person had picked step 2500 in the first job by eye.

This is one run of each with one seed per prompt. A higher score did not always mean a better-looking face: by eye, the close-up faces of the second job looked more distorted than those of the third.

The person then marked the pictures they would keep, on a review page with every sample. Five of eight marks were at step 2500, the step the scores also led with. But the job with the highest likeness score and no bleed got one mark, and the other two got four and three. One mark was on a picture without the trigger, which the score counts as bleed. So a score can rank the trainings differently from the person's eye, and it stays a lead to look at, not a verdict.

Not checked yet: different trigger words, a different seed, jobs with control pictures.

## Not tested live

- A lost reply.
- A stopped job whose process still lives.
- A checkpoint or dataset that is changed after the plan.
- A save whose `optimizer.pt` fails.
- Gemini CLI, OpenCode and Antigravity CLI.
- `run_experiment` with a grant from a real AI client.
- macOS.
