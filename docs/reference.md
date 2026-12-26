# Tool reference

What each tool does, what it never tells, and where the limits are. New here? Start with the [README](../README.md).

## How it works

1. **Look.** The client reads the state of AI Toolkit.
2. **Plan.** A `plan_` tool checks what you want and describes it. It stores the plan on your computer and sends no change to AI Toolkit. A plan is valid for 15 minutes.
3. **Approve.** You read the plan and say yes.
4. **Run.** `run_experiment` runs that plan once. `get_experiment` shows what came of it.

A **job** is what AI Toolkit calls a training. A **checkpoint** is a saved LoRA file. A **step** is one small piece of training work. A **trigger** is the word that calls up your subject. A **queue** is the waiting line of a GPU.

The tools name jobs, datasets, plans and results by codes such as `job-…`, `ds-…`, `plan-…` and `exp-…`, each with 24 characters after the hyphen. The client gets them from the tools. No tool lists plans: if a plan is unknown or expired, make a new one.

When an argument is wrong, the message names it, such as `limit: Input should be a valid integer`. It never repeats the value. An unknown name that is not a plain word is shown as `(unnamed)`.

## Permissions

Nothing may run until you add its name to `ATK_ENABLE` in the [settings file](install.md#settings). There are five:

| Name | Plans that it lets run |
|---|---|
| `train_create` | Add a new training to AI Toolkit, without starting it |
| `train_start` | Start a job, or continue one |
| `train_save` | Save a checkpoint now, or make samples now |
| `train_stop` | Stop a running job. This includes the save before the stop |
| `captions` | Change the caption files of a dataset, or restore them |

Planning needs no permission. A plan says which one it needs (`needs_grant`) and whether you gave it (`granted`).

## All tools

Only `run_experiment` changes something in AI Toolkit or in a dataset. All other tools change nothing there. All tools keep short records on your own computer, such as the codes above.

| Tool | What it returns | What it does not return |
|---|---|---|
| `get_status` | Whether AI Toolkit answers, its GPUs, queues and active jobs with their names, and your permissions | AI Toolkit's status texts, which can hold a path |
| `list_jobs` | Jobs, newest first: name, state, model family, steps, and whether the process still runs | Prompts, trigger, model name |
| `get_job` | One job's recipe, counts of errors and saves in its log, and the trend of the loss | Lines of the log. Prompts, trigger, model name and status text come only with `include_text` |
| `list_checkpoints` | File name, step and size of the checkpoints that exist, and the steps whose file was deleted | The folder, or which checkpoint is best |
| `view_samples` | **One picture** with samples side by side, by step and prompt number | Prompt text, unless `include_text` is set. Scores |
| `score_samples` | For each step, how much the faces look like the person in the training pictures, with and without the trigger | Pictures, paths, prompt text, or a verdict |
| `compare_jobs` | Whether the samples of one job are better than those of another, on matched prompts, and which settings differ | Pictures, prompt text, triggers, names, paths, or a cause |
| `list_models` | The models of AI Toolkit's form for a new job, and which of them a plan can use | Whether a model is already downloaded |
| `list_datasets` | Names of the datasets and the number of pictures | Pictures, captions, folders |
| `check_captions` | Counts of what a dataset's captions say: missing and broken ones, the trigger, identical captions, length | Caption text and common words, unless `include_text` is set. File names |
| `plan_new_training` | A plan for a new training: what it starts from, the dataset's name, settings, counts of pictures and captions, the expected files and their steps, and warnings | The text of prompts and captions, and folders. Of free text it gives the length |
| `plan_job_action` | A plan to start, save, sample or stop a job, with warnings and what is in the way | Prompts, folders |
| `plan_caption_edit` | A plan to change captions: how many, with each picture's code and hashes before and after | Caption text, unless `include_text` is set. File names |
| `plan_caption_restore` | A plan to undo a caption edit | The same |
| `run_experiment` | The record of the run that it started, or `busy` | Settings and prompts of the plan |
| `get_experiment` | The record of a run: its state, the requests that were sent, and the result | Settings and prompts of the plan |
| `list_experiments` | The plans that were run here, newest first | What somebody did in AI Toolkit's own web UI |

No tool returns the Hugging Face token from AI Toolkit's settings, or your `ATK_TOKEN`. Names of jobs, datasets, files and GPUs are shown, so do not put private words in them. A job name that is not a plain folder name, such as one with a `/`, is not shown: `name` is `null`, and the job has only its code. The model name that comes with `include_text` can be a path on your computer.

What a tool returns goes to your AI client, and usually to the company that runs its model. This includes the pictures of `view_samples`.

## Looking at jobs

**State and process.** `state` is what AI Toolkit's web UI says. **“Stopped” can come too early:** AI Toolkit writes it as soon as it has asked the training to stop, and the training can need some time to end. `process_alive` says whether a process with the job's number still exists on this computer. After a job has ended, another program can get the same number. `process_alive` is then true for a job that is really over.

**Steps.** `total_steps` comes from the job's config, which the trainer follows. For a job that was extended, AI Toolkit's web UI can still show the old number.

**Loss.** The loss does not measure how much a picture looks like your subject. Use the samples to choose a checkpoint.

**Log counts** are lines, not accidents: one crash can give several. Only the last run is counted, and only the last 5 MiB of a long log.

**Samples.** `view_samples` shows at most 24 pictures, in one grid. Without a choice it shows four steps, spread over the training, and the first four prompts. **You judge them by eye;** [`score_samples`](#likeness-scores) can add numbers. Compare pictures of the same prompt number. `baseline_step` is 0 when a picture from before the training is in the grid. `matched` is normally `null`, because AI Toolkit does not write down the prompt beside each picture. Video, sound and text samples are not shown. A full grid can be a large picture: 2.0 to 3.8 MB in our live check. Claude Code and Codex showed grids of 16 and 20 pictures; the other clients have not been tried.

If a job was trained again into the same folder, old and new samples can be mixed. `problems` warns when the times of the files show it.

### Likeness scores

`score_samples` puts numbers on what the grid shows, for a LoRA of one person. It needs an [optional set-up](install.md#likeness-scores-optional) with the settings `ATK_SCORE_PYTHON`, `ATK_SCORE_SOURCE` and `ATK_SCORE_MODELS`. Without it, `scored` is `false` and `detail` names the setting. It needs no permission, because it only reads and uses the CPU.

A score is the similarity of two faces times 100: the largest face of a sample against the training pictures, on average. The numbers are those of the Kiko Likeness Score node. A score can be a little below 0.

| Field | Meaning |
|---|---|
| `likeness` | The mean score of the pictures whose prompt holds the job's trigger |
| `bleed` | The same for the prompts without the trigger. High means that the person appears where nobody asked |
| `separation` | Likeness minus bleed |
| `no_face` | Pictures without a face. They are not in the means |
| `lines` | 42 or more is a match, 36 or more is borderline |
| `references` | How many training pictures were used, and `own_median`: what they score against each other. Do not expect more than that from a sample |
| `leads` | The steps with the highest separation among those whose likeness reaches the match line. Equal steps are all named. It can be empty |

`null` means that there was no face, or no such prompt. Without a trigger in the job, every prompt counts as one without it: likeness cannot be told from bleed, and there are no leads. The same is true when no picture without the trigger shows a face, so use a sample prompt such as “a person in a garden”.

**A score is a hint, not a verdict:**

- Training previews are one seed per prompt at preview settings. Small differences between steps mean little.
- The references are the training pictures themselves. The scores say nothing about new poses, and nothing about style, hands or picture quality.
- Look at the pictures of a lead with `view_samples` before you choose a checkpoint. Its file may already be deleted: see `list_checkpoints`.
- Which prompts hold the trigger comes from the job as it is now. If you edited the prompts after the training, the scores can be in the wrong column.

**Limits.** One call scores at most 120 pictures. Without `steps`, a longer run is thinned evenly, with the first and the last step, and `steps_left_out` lists the rest. At most 24 training pictures are used, spread evenly by file name. Links and files above 32 MiB are left out. The helper is stopped after 60 seconds plus 2 seconds for each picture, so a call can take minutes. If your client stops waiting before that, choose fewer steps.

**Which training pictures.** Those of the dataset in the job's config, if it is one folder inside AI Toolkit's datasets folder. Otherwise give a handle from `list_datasets` in `dataset`.

**Licence.** The two face models are for non-commercial research use only. You install them yourself; ATK MCP never ships or downloads them.

### Compare two jobs

`compare_jobs` answers “is this training better than that one, and on what evidence?”. Give two jobs: `job` and `compare_to`. It uses the samples that both already made and scores them like `score_samples`, so it needs the same [optional set-up](install.md#likeness-scores-optional). It renders nothing and needs no permission. Every difference is **`job` minus `compare_to`**, in points.

Both jobs are measured against the same training pictures: those of the dataset that `job` trained on, or the `ds-…` handle that you give in `references`.

**What is paired.** Prompt 0 of one job with prompt 0 of the other, and so on, but only when

- the texts are the same. Each job's own trigger word may differ: it counts as the same thing in the same place;
- both prompts have their job's trigger, or both have none;
- the conditioning pictures are the same: control pictures, and an adapter's test pictures, which AI Toolkit gives to the prompts in turn. Only their places are compared, not the files;
- the sample settings are equal: `seed`, `walk_seed`, `sample_steps`, `guidance_scale`, `width`, `height`, `sampler`, and the less common ones such as the negative prompt. A seed or size that one prompt sets for itself counts too, also as an option in its text (`--d 42`). A random seed (`-1`) never matches.

One different setting means that **no** pictures are paired. The scores of each job are still shown.

| Field | Meaning |
|---|---|
| `verdict` | `result` (see below), `detail` in words, and `better`: what each job does better on average |
| `jobs` | For each job its family (`null` when `list_models` does not know it), state, scored steps, last and best step and `problems`. `dataset` is `same_folder`, `different_folders` or `unknown` |
| `matched` | The paired prompt numbers, why others are not paired, and which sample settings differ |
| `recipe_differences` | Every setting that differs between the two configs. Numbers, switches and AI Toolkit's own choices are shown; anything else only as `differs`. Settings with a name that AI Toolkit's own list does not have are one entry, `other settings`, with their `count` |
| `scores` | Likeness, bleed and separation of each job at each scored step, over all its prompts |
| `paired` | The difference for each paired prompt at each step that both jobs have. `null` means that a face is missing on one side |
| `summary` | `last`: each job's last sampled step. `best`: each job's step with the highest likeness that reaches the match line. `same_steps`: all steps that both have. Each with the mean difference and the pairs that each job wins, for prompts with the trigger (more is better) and without it (less is better). When a job has not finished and the last steps differ, `last` has `comparable: false` with the `reason`, and it does not count for `verdict` |

| `result` | Meaning |
|---|---|
| `observed_difference` | At least one pair that counts differs by more than 3 points |
| `no_clear_difference` | No pair that counts differs by more than 3 points. `detail` says so when a job has not finished |
| `unmatched` | No prompt matches |
| `unmatched_settings` | The sample settings differ |
| `not_scored` | The optional set-up is missing, or no pair shows a face on both sides |

`one_recorded_difference` is true when the pictures could be compared and exactly one setting differs between the configs. **Even then it is not a proven cause:** there is one run of each.

**What it cannot see.** It reads the configs as they are now. Captions or pictures that you changed in the same dataset folder are not in a config, so they are not in `recipe_differences`. If the two jobs trained on different folders, the references can favour `job`; `caveats` says so. Read the caveats, and look at the pictures of both jobs with `view_samples`.

**Limits.** At most 120 pictures of each job. When a job has more, both keep the same steps where possible, and always their own last one. `steps_left_out` lists the rest, and the best step is the best of the scored ones. With two full jobs the helper may need up to ten minutes before it is stopped. If your client stops waiting before that, there is no smaller choice yet.

### Old checkpoints

**AI Toolkit deletes old checkpoints while it trains.** It keeps only the newest ones; the job's setting `max_step_saves_to_keep` says how many. A plan of `plan_new_training` sets this number high enough to keep every scheduled save. Files from extra “save now” requests count too, so they can push old ones out. For a job you made in AI Toolkit itself, its own setting counts.

- The final file has no step in its name. `list_checkpoints` reads its `step` from the file itself, and shows `null` when that is not possible. `saved_steps` holds only the files with a step in their name.
- `list_checkpoints` lists the deleted steps from the log of the last run. If this cannot be known, `deleted_steps` is `null` and `problems` says why.
- A “save now” can also make AI Toolkit delete the oldest one. The plan warns you.
- A job that trains only an embedding names its files differently. Its checkpoints are not listed, and its steps can look deleted.

## Planning a new training

`plan_new_training` needs a name, a dataset, a trigger (or none), sample prompts and one starting point:

- **`from_job`:** the recipe of an old job. Its dataset, trigger, prompts and other traces are left out, and `dropped` names them.
- **`model`:** one of AI Toolkit's own presets from `list_models`, if `can_plan` is true. For other models, set up one job in the web UI and plan from it.

A preset uses AI Toolkit's default memory settings, which may not fit your GPU. The plan warns you. A plan from a finished job of the same model keeps settings that already ran on your computer.

`steps` and `changes` adjust settings that exist, for example `{"train.lr": 0.0002}`. The model, the folders and what the plan sets itself cannot be changed.

**Check what the plan starts from.** `starting_point` has the old job's code and name, or the preset's name. `dataset` has the dataset's code and name, with the counts.

**Check the steps.** `expected` has the number of checkpoint files (`checkpoints`) and pictures (`samples`). `save_steps` and `sample_steps` say at which steps they are made, the end of the run included. Each has a `count` and the first 20 `steps`. A plan warns when the run is too short for its schedule: when there is no save before the final file, or no samples between the first and the last ones.

**The name decides the folder.** AI Toolkit writes the results into a folder with the job's name. If that folder already exists, AI Toolkit would continue from the files in it. So a plan with such a name is refused; choose another one. A name that a job already has is refused too.

Every plan keeps all scheduled saves, so it changes `save.max_step_saves_to_keep`, and `notes` says so; [extra saves can push old ones out](#old-checkpoints). When sampling is on, it also makes samples before the first step, so that you can compare with the untrained model. When sampling is off, there are no samples at all. Use at least one prompt **without** the trigger. It shows whether your subject also appears where you did not ask for it.

Not possible: jobs with several datasets, masks or control pictures, sliders, training a whole model, and starting from another LoRA. A dataset folder that is a link is refused. Pictures in linked sub-folders are not counted, because AI Toolkit does not train on them.

Between plan and run, the numbers of pictures, captions and captions with the trigger must stay the same. A caption that you reworded in that time is **not** noticed when these numbers stay the same. The GPU number is not checked either: look at `get_status`.

Running this plan adds the job. It does **not** start it. Starting needs a second plan.

## Planning an action on a job

`plan_job_action` takes a job and one action.

### `start`

The plan says whether this is the first start or continues from a checkpoint (`mode`), and from which step (`from_step`). AI Toolkit continues from the newest file in the job's folder.

**Starting a job also starts its queue, and a queue starts whatever waits in it.** That could be somebody else's job. So a start is refused while another job runs, waits or is stopping on the same GPU. The job itself must not be active either. `blocked_by` in the plan names what is in the way, and running the plan answers `busy`.

- A job that has ended is also in the way while a process with its number exists. The number may belong to another program by now. AI Toolkit's web UI can then still start your job.
- A start is refused when it is not certain which folder the training writes to. This happens when the job's own config names a relative or different folder, or another name.
- AI Toolkit continues from the newest file whose name starts with the job's name, also when it is a copy that you made, such as `myjob-backup.safetensors`. A start is refused then, and the message names the file. Only a copy that you made yourself may be moved out of the folder. **Never move AI Toolkit's own files**, such as `optimizer.pt`, the `samples` folder and step files. They can be named here when the job's name is short: the name `opt` is also the beginning of `optimizer.pt`. Start such a job in AI Toolkit's web UI.
- A start is refused when the job's settings hold a dollar sign with an opening brace. AI Toolkit would replace it by a value of its environment, which can be your Hugging Face token, and write that into the job's log. You can still save, sample and stop such a job.
- Other programs on the GPU cannot be named. You get a warning when the GPU already uses 4 GiB or more.
- ATK MCP looks again between adding the job to its queue and starting the queue. If something changed or came in between, ATK MCP does not send the queue start, and the result is `partial`. Your job is in the queue then. **It may already be running**, if its queue was running anyway. Check `get_job` and `get_status`.
- `complete` means that the job is in its queue and the queue runs. It does not wait for the training to begin: look with `get_job`.

### `save_now` and `sample_now`

The training saves a checkpoint, or makes samples, after its current step. The job must be running and its process must exist. ATK MCP waits up to 10 minutes. A save is `complete` only when the new checkpoint and the file `optimizer.pt`, which AI Toolkit needs to continue well, are both written. For samples, `complete` means that the training took the request; the pictures come a little later.

### `stop`

**A stop loses the steps since the last save, unless the plan saves first.** Saving first is the default. Even then a few steps are lost: the training goes on while ATK MCP makes sure that the save is complete. The steps after `saved_step` in the result are gone.

With `save_first=false` the plan estimates how many steps are lost (`steps_lost`). The number is from the time of the plan. The training goes on until the stop, so the real loss can be different. `null` means that nobody knows.

- When it saves first, the job is stopped **only** after the save is complete. If the save fails or is not confirmed within 10 minutes, the result is `partial` and **the job keeps running**. The same happens when somebody changed the job during the wait, or when AI Toolkit is writing another checkpoint at that moment: the save is there (`saved_step`), and the stop is not sent. The stop is also not sent when it is unknown whether the save request arrived (`unknown`), or when the log could not be read before it (`failed`).
- To be sure of the save, ATK MCP reads two lines that AI Toolkit writes into its log: “Saved optimizer” and “Could not save optimizer”. If a later AI Toolkit words them differently, a stop that saves first ends as `partial` and does not stop the job. The same happens if any other save fails in that time.
- Without a save, a stop is `busy` while AI Toolkit writes a checkpoint, because it would damage the file.
- After the stop, ATK MCP waits up to 90 seconds until the process is gone. If it is not, the result is `partial`: check `list_jobs` before you start anything else.
- A job that only waits in the queue cannot be stopped here. Take it out in AI Toolkit's web UI.
- A stopped job can be started again.

While a save or sample request waits, a stop of the **same** job is `busy`, for up to 10 minutes. If it is urgent, stop the job in the web UI.

## Captions

A **caption** is the text file beside a picture, with the same name: `a.txt` for `a.jpg`. AI Toolkit's trainer reads it as the description of the picture.

### Check them

`check_captions` takes a dataset, and the trigger if you want it counted. It reads the files as the trainer does, also in sub-folders. Every picture is in exactly one of these counts:

| Field | Meaning |
|---|---|
| `with_text` | The caption has text |
| `without_caption`, `empty` | No file, or a file without text. The trainer uses the job's default caption if it has one, and puts the trigger in front, but not in a regularisation dataset |
| `not_utf8` | **The training stops with an error** when it reads such a file |
| `too_large` | Over 64 KiB. ATK MCP does not read it |
| `links` | The caption is a link. ATK MCP does not follow it; the trainer does |
| `unreadable` | Not a plain file, or no permission |

`trigger` counts the captions with text:

- `with`: the trigger is there as a whole word, with the same upper and lower case. The placeholders `[trigger]` and `[name]` count too, because the trainer replaces them. Of these, `first` and `elsewhere` say where it is, and `more_than_once` counts repeats.
- `only_inside_another_word`: for example `mabel` in `mabels`. The trainer takes that for the trigger and does not add it.
- `without`: the trigger is not there. The trainer then puts it in front, if the job has a trigger, but not in a regularisation dataset.

With caption dropout, the trainer leaves out any caption at some steps, whatever it says.

`identical` counts pictures with the same text as another one. `words` is the length of the captions. `shared_caption` counts pictures that share one file: `a.jpg` and `a.png` both use `a.txt`.

With `include_text` you also get a list of up to 500 pictures, those without text first. Each has its `img-…` code, its `status` (`text`, `missing`, `empty`, `not_utf8`, `too_large`, `link` or `unreadable`) and its caption, or `null`. `captions_left_out` counts the rest. You also get `common_terms`: up to 20 words or two-word phrases that are in the most captions, in at least two, without the trigger and small words such as “the”. **This is where captions decide what a LoRA learns.** What you name in nearly every caption can get tied to those words instead of the trigger. What you never name can get tied to the trigger.

If your job uses another caption extension than `txt`, give it in `caption_ext`. Only pictures are looked at, not videos or sound.

### Change them

`plan_caption_edit` has four operations:

| `operation` | Give | What it does |
|---|---|---|
| `replace` | `find`, `replace_with` | Replaces a word or phrase. Whole words only, upper and lower case as given |
| `add` | `text`, `position` | Adds text at the `start`, `after_trigger` or at the `end`. A caption that has the text already stays. `after_trigger` needs `trigger`, and leaves captions without it alone |
| `remove_term` | `term` | Takes a word or phrase out, with the comma or space that it would leave |
| `set` | `images`, `texts` | Gives up to 20 pictures a new caption, also one that had none |

`images` limits the first three to chosen pictures. They never make a caption for a picture that has none.

The plan shows how many captions change. For up to 200 of them it shows the `img-…` code and the start of the SHA-256 before and after; `images_left_out` counts the rest. **Ask for `include_text` to read the changes before you say yes.** `backup` says how large the backup will be.

- **The trigger is guarded.** An edit that takes it out of a caption is refused, unless you set `allow_trigger_removal`. The guard knows the trigger that you give, the triggers of all jobs that have this dataset, and the placeholders. If it knows no trigger, the plan warns you.
- **A job that uses the dataset blocks the edit** while it waits, runs or is stopping: the trainer reads captions also in the middle of a training. This includes AI Toolkit's own caption jobs, a job that is stopped while its process still exists, and a job whose pictures cannot be known: its config cannot be read, or it names a list of files or a folder that is not found here. ATK MCP does not open such a list.
- **Any change voids the plan.** If a picture or a caption of the dataset was added, removed or changed since the plan, `run_experiment` refuses.
- A caption that is a link, over 64 KiB or not UTF-8 is never changed. An edit that includes one is refused; choose other pictures with `images`.
- Files are written as UTF-8 without a byte-order mark. A line break at the end stays if there was one, and none is added.
- Only datasets directly in AI Toolkit's datasets folder can be changed, never a link.

**Caches.** AI Toolkit keeps caches in the dataset folder, and ATK MCP does not touch them. The cache of text embeddings is named by the text of the caption. A changed caption therefore gets a new entry in the next training, and the old one stays unused on your disk. The cache of pictures does not depend on captions. If a picture has a boxes file (`a.boxes.txt`), the plan warns you: the file counts the words of the caption and may no longer fit.

**How it is written.** First all captions of the dataset are copied, not only the ones that change. Links, broken and too large files are not copied, and not changed either. Then each file is written beside the old one and takes its place in one step. ATK MCP reads all captions again at the end:

- `complete`: every planned caption is as planned, and no other one changed.
- `partial`: it stopped at a caption that somebody changed or that could not be written, or another caption changed meanwhile. `done` and `remaining` list the pictures. Nothing is tried again.
- `failed`: no caption was written by this plan.
- `unknown`: the server ended during the run, or the disk did not confirm a write. `get_experiment` compares the files at that moment: `as_planned` and `not_as_planned` list the pictures.

`written` counts the captions that the run wrote, in the order of the plan. `uncertain` is 1 when it is not known whether the next one was written.

Do not start a training in the web UI while a caption plan runs. ATK MCP looks for such a job right before the first write, and not after it.

### Undo

`plan_caption_restore` takes the `exp-…` code of a caption run, also one that ended as `partial` or `unknown`. It puts back every caption that the run wrote, byte for byte. A picture that had no caption loses its new one. All other captions stay as they are, also those that the run had planned and not reached. A run that wrote nothing cannot be undone. `images` limits it to chosen pictures.

The restore is refused, and names the pictures, when it could take something that is not from that run:

| Field | Meaning |
|---|---|
| `edited_since` | The caption was edited again after the run |
| `uncertain` | The run was interrupted, and nobody knows whether it or somebody else wrote this caption |
| `pictures_changed` | Other pictures use the caption file now, for example a new `a.png` beside or instead of `a.jpg` |

With `force` the plan lists these pictures, and running it replaces the captions that they have now. It is also refused without `force` when the folder has the same number (inode) as at the run and its disk has another one. That can be the same folder after a restart, or a copy on another disk. With `force` the plan warns that the folder could not be proven to be the same. A restore is always refused when the folder's number is another one, or when the backup does not fit the plan of the run. Each restore makes its own backup first, so you can undo it in the same way.

Backups are in `ATK_STATE`, in the folder `backups` of this AI Toolkit's records, which only you can read. **They are never removed.** They hold your captions, so delete old ones yourself when you no longer need them.

## Running a plan

`run_experiment` first looks whether everything is still as planned. If the job, the files to continue from (the checkpoint and `optimizer.pt`), the dataset's numbers or, for a caption plan, any of its files changed, it refuses, and you need a new plan. Then it works in the background; ask `get_experiment` for the result.

| State | Meaning | What to do |
|---|---|---|
| `submitted`, `running` | It is working | Ask again later |
| `complete` | The result was seen | |
| `partial` | A part was done. `requests` and `detail` say which | Read `detail` |
| `failed` | Nothing was changed: AI Toolkit refused, did not answer, or something was in the way at the last look | Make a new plan |
| `unknown` | A request was sent, and nobody knows whether it worked | Look in AI Toolkit's web UI before you plan again |
| `busy` | Nothing was sent, because something is in the way now | Run the same plan again, until it expires |

**Each request is sent at most once.** Running the same plan again only shows its record. After `unknown` nothing is sent a second time.

- `busy` comes only from the first look and leaves no record. If something gets in the way after that, right before the request, the state is `failed`.
- One new training, start or caption change runs at a time. Each job has its own turn for save, sample and stop.
- Keep your client open while a run is working. If the server ends in between, the record becomes `unknown`. If that happens while a stop waits for its save, the stop is never sent.
- In the moment after a job starts again, AI Toolkit can still hold the old process number. A stop planned and run in that moment could reach the wrong program. The stop button of the web UI has the same gap.

## Limits

- ATK MCP must run on **the same computer** as AI Toolkit, and it uses only a loopback address such as `127.0.0.1`. AI Toolkit must not run in a container that sees other paths.
- **Linux and macOS.** Windows is untested.
- It was written from the source of AI Toolkit 0.14.6 and [used live](verification.md) with that version only. Other versions can behave differently.
- The training folder and the datasets folder in AI Toolkit's settings must exist and have absolute paths. See [a new AI Toolkit](install.md#a-new-ai-toolkit).
- A job's output folder that is a link is not used.
- An answer from AI Toolkit larger than 32 MiB is refused. For a very long training, `get_job` can then have no loss.
- Plans and records stay on your computer, in the folder `ATK_STATE`. Plans hold your sample prompts, folder paths and the new text of captions, and backups hold your captions. Expired plans are not removed.

## What it sends to AI Toolkit

AI Toolkit changes things even on some requests that look like reading. So ATK MCP has a fixed list, and refuses everything else.

**To look:** `/api/auth`, `/api/gpu`, `/api/queue`, `/api/jobs`, a job's `log` and `loss`, `/api/model_archs`, `/api/datasets/list`, `/api/settings` and `/api/caption/getBatch`. The settings also hold your Hugging Face token. ATK MCP keeps only whether there is one.

**To act, only from an approved plan:** `POST /api/jobs` to add a job, a job's `start`, `save_now`, `sample_now` and `stop`, and `/api/queue/<gpu>/start`.

Captions are not sent to AI Toolkit: ATK MCP writes the files itself.

**Never, whatever you allow:**

| Request | What it would do |
|---|---|
| `/kill` | End a job's process at once |
| `/delete` | Delete a job and its folder |
| `/mark_stopped` | Call a job stopped without stopping it |
| `/api/queue/<gpu>/stop` | Stop a queue and the job in it |
| `/api/files/delete` | Delete a file |
| `/api/img/delete` | Delete a picture |
| `POST /api/settings` | Change AI Toolkit's settings |
