"""plan_job_action, and what each kind of plan does in AI Toolkit. Captions are in caption_edit.

For each operation there is a check, right before the run and without any request that acts, and
an act, in the worker. A check raises a Problem when the plan is void, and gives the reasons when
the plan has to wait.
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from . import outputs
from .client import ACTIVE, Client, Problem
from .jobs import JobHandle, attempt
from .new_training import refuse_leftover, refuse_placeholders
from .recipe import number, planned_steps, process_of, section
from .resume import UNCERTAIN, Resume, mark, resume_of
from .run_record import Run
from .status import gpus_of
from .store import CAPTION_OPERATIONS, digest
from .training_log import log_end, optimizer_saved, read_since

Action = Literal["start", "save_now", "sample_now", "stop"]
POLL_SECONDS = 2
SAVE_SECONDS = 10 * 60
STOP_SECONDS = 90
GPU_IN_USE_MIB = 4096
KEPT_SAVES = 5  # the trainer's default
SAVING = "Saving model"  # the trainer's status text while it writes a checkpoint
CHANGED = "The job or its files changed after the plan. Look again and make a new plan."
IS_SAVING = "The trainer is writing a checkpoint, and a stop now would damage it. Try again soon."
UNBOUND = (
    "This plan will not be run, because a change of the checkpoint would go unnoticed."
)
NOT_RUN = (
    "The job was queued, and this server did not send the queue start. If its queue was already"
    " running, the job may run now: check get_job and get_status."
)
NOT_STOPPED = " The job was not stopped."
NOTES = {
    "start": "Nothing was sent. Running the plan queues the job and lets its queue run.",
    "save_now": "Nothing was sent. The trainer saves after its current step.",
    "sample_now": "Nothing was sent. The trainer makes the samples after its current step.",
    "stop": "Nothing was sent. A stopped job can be started again and continues from its newest"
    " checkpoint. The step count can be a few seconds old.",
}


class Ended(Problem):
    """What a plan waits for can no longer come: the run is over, or its save failed."""


def gpus_in(gpu_ids: Any) -> set[str]:
    return {part.strip() for part in str(gpu_ids).split(",")}


def in_the_way(
    row: dict, rows: list[dict], job_handle: Callable[[str], str]
) -> list[str]:
    """Why this job cannot start now: whatever waits, runs or still lives on one of its GPUs."""
    found = []
    for other in rows:
        if not gpus_in(row.get("gpu_ids")) & gpus_in(other.get("gpu_ids")):
            continue
        name = outputs.shown_name(other.get("name")) or job_handle(other.get("id"))
        state = other.get("status")
        if state in ACTIVE:
            found.append(f"The job {name} is {state} on a GPU that this job uses.")
        elif outputs.alive(other.get("pid")):
            found.append(
                f"The job {name} has ended, but a process with its number"
                f" ({other['pid']}) exists. It may still be closing, or the number may belong"
                " to another program now."
            )
    return found


def check_startable(row: dict, resume: Resume) -> None:
    """Refuse a start that would load a foreign file or print a secret into the job's log."""
    try:
        refuse_placeholders(json.loads(row["job_config"]))
    except (KeyError, TypeError, ValueError, RecursionError):
        raise Problem(
            "This job's config cannot be read, so it is not started."
        ) from None
    if resume.stray:
        raise Problem(
            f"AI Toolkit would continue from {resume.stray}, because it is the newest file whose"
            " name starts with the job's name. It is not a checkpoint that this job saved. Never"
            " move AI Toolkit's own files: optimizer.pt, the samples folder and step files. Only a"
            " copy you made yourself may be moved out of the folder; then plan again. Otherwise"
            " start this job in AI Toolkit's web UI."
        )


def check_running(row: dict) -> None:
    if row.get("status") != "running":
        raise Problem(
            "This job is not running, so there is nothing to save, sample or stop. A waiting job"
            " can be taken out of the queue in AI Toolkit's web UI."
        )
    if row.get("pid") is None:
        raise Problem(
            "This job is still starting: AI Toolkit has no process number yet. Try again soon."
        )
    if outputs.alive(row["pid"]) is False:
        raise Problem(
            "AI Toolkit says that this job is running, but its process is gone. Check the web UI."
        )


def deleted_by_a_save(row: dict, folder: Path) -> list[str]:
    """One more save makes the trainer delete the oldest ones (clean_up_saves)."""
    keep = number(section(process_of(row), "save").get("max_step_saves_to_keep"))
    keep = KEPT_SAVES if keep is None else keep
    steps = {c.step for c in outputs.checkpoints(folder, row["name"]) if not c.final}
    if keep < 1 or len(steps) < keep:
        return []
    return [
        f"The job keeps {keep} step checkpoints and has {len(steps)}, so this save deletes the"
        " oldest."
    ]


class JobActions:
    def plan_job_action(
        self, job: JobHandle, action: Action, save_first: bool = True
    ) -> dict:
        """Plan one action on an existing job, store it for 15 minutes and return a plan_id. Nothing is sent. start queues the job and lets its queue run: mode says whether it is the first start or resumes, from_step from where, and blocked_by what has to end first. save_now and sample_now ask a running trainer to save a checkpoint or make samples. stop ends a running job; by default it saves first and stops only when the save is complete. With save_first=false the steps since the last checkpoint are lost, and steps_lost says how many; null means unknown. save_first matters only for stop. Show the person the plan and its warnings before running it."""
        row = self._training(self._row(job))
        training = self.client.settings()["training"]
        resume = resume_of(row, training)
        body = {
            "operation": action,
            "job": job,
            "name": row["name"],
            "gpu_ids": row.get("gpu_ids"),
        }
        if action == "start":
            check_startable(row, resume)
            about = self._about_start(row, resume)
        else:
            check_running(row)
            about = self._about_running(row, resume, action, save_first, training)
        if action == "stop":
            body["save_first"] = save_first
        binding = self._job_binding(row, action, resume)
        shown = {"state": row.get("status"), "step": row.get("step")}
        note = {"note": NOTES[action]}
        return body | shown | about | note | self.preview(body | {"binding": binding})

    def _about_start(self, row: dict, resume: Resume) -> dict:
        warnings, total = list(resume.warnings), planned_steps(process_of(row))
        if None not in (resume.step, total) and resume.step >= total:
            warnings.append(
                f"The job has already reached its {total} steps, so it would train no further."
            )
        if resume.mode is None:
            warnings.append(UNBOUND)
        return {
            "mode": resume.mode,
            "from_step": resume.step,
            "blocked_by": in_the_way(row, self.client.jobs(), self.job_handle),
            "warnings": warnings + self._gpu_warnings(row),
        }

    def _about_running(
        self, row: dict, resume: Resume, action: str, save_first: bool, training: Path
    ) -> dict:
        saves = action == "save_now" or action == "stop" and save_first
        if saves:
            if resume.mode is None:
                raise Problem(
                    f"{UNCERTAIN} A save in this folder could not be confirmed."
                )
            folder = outputs.folder(training, row["name"])
            return {"warnings": deleted_by_a_save(row, folder)}
        if action == "sample_now":
            return {"warnings": []}
        step, lost = number(row.get("step")), None
        if None not in (step, resume.step):
            lost = max(step - resume.step, 0)
        return {"steps_lost": lost, "warnings": list(resume.warnings)}

    # Checks

    def check_plan(self, body: dict) -> tuple[list[str], list[str]]:
        """The warnings and the reasons to wait, or a Problem when the plan is void."""
        operation = body["operation"]
        if operation == "create":
            self._check_create(body)
            return [], []
        if operation == "start":
            return self._gpu_warnings(body), self._look_at_start(body)
        if operation in CAPTION_OPERATIONS:
            return [], self._look_at_captions(body)
        return [], self._look_at_running(body)[1]

    def _look_at_running(self, body: dict) -> tuple[dict, list[str]]:
        """The row of a job to save, sample or stop, and the reasons to wait."""
        row = self._planned(body, self._row(body["job"]))
        check_running(row)
        cuts = body["operation"] == "stop" and not body["save_first"]
        return row, [IS_SAVING] if cuts and row.get("info") == SAVING else []

    def _check_create(self, body: dict) -> None:
        name, config, binding = body["name"], body["config"], body["binding"]
        if self.create_binding(name, config, binding["dataset"]) != binding:
            raise Problem("The dataset or a folder changed after the plan. Plan again.")
        # The binding holds the folders of the settings; the config must name the same ones.
        process = config["config"]["process"][0]
        used = [process["training_folder"], process["datasets"][0]["folder_path"]]
        if digest(used) != binding["folders"]:
            raise Problem("AI Toolkit's folders changed after the plan. Plan again.")
        if any(row.get("name") == name for row in self.client.jobs()):
            raise Problem("AI Toolkit already has a job with this name. Plan again.")

    def _look_at_start(self, body: dict) -> list[str]:
        """What blocks the planned start now."""
        row, others = self._start_rows(body)
        return in_the_way(row, [row, *others], self.job_handle)

    def _start_rows(self, body: dict) -> tuple[dict, list[dict]]:
        """The job, when it is still as planned, and all others, from one read."""
        job_id = self.store.get("job", body["job"])["id"]
        rows = self.client.jobs()
        row = next((r for r in rows if r.get("id") == job_id), None)
        if row is None:
            raise Problem("AI Toolkit no longer has this job. List the jobs again.")
        return self._planned(body, row), [r for r in rows if r is not row]

    def _planned(self, body: dict, row: dict) -> dict:
        """The row, when it is still what the plan was made for."""
        self._training(row)
        resume = None
        if body["operation"] == "start":
            resume = resume_of(row, self.client.settings()["training"])
            if resume.mode is None:
                raise Problem(f"{UNCERTAIN} {UNBOUND}")
            check_startable(row, resume)
        if self._job_binding(row, body["operation"], resume) != body["binding"]:
            raise Problem(CHANGED)
        return row

    def _job_binding(self, row: dict, operation: str, resume: Resume | None) -> str:
        parts = [row.get(k) for k in ("id", "name", "gpu_ids", "job_config")]
        if operation == "start":
            parts += [resume.mode, resume.step, resume.files]
        else:
            parts.append(row.get("pid"))  # another run of the job is another process
        return digest([self.client.url, operation, *parts])

    def _training(self, row: dict) -> dict:
        if row.get("job_type") != "train":
            raise Problem("This job is not a training, so it is left alone.")
        return row

    def _gpu_warnings(self, job: dict) -> list[str]:
        """Other programs on the GPU cannot be named from here, only their memory seen."""
        problems: list[str] = []
        gpus = attempt(problems, lambda: gpus_of(self.client.read("/api/gpu")))
        return problems + [
            f"GPU {gpu['index']} already uses {gpu['memory_used_mib']} MiB. Another program may"
            " be working there."
            for gpu in gpus or []
            if str(gpu["index"]) in gpus_in(job.get("gpu_ids"))
            and (number(gpu["memory_used_mib"]) or 0) >= GPU_IN_USE_MIB
        ]

    # Acts

    def act(self, run: Run, body: dict) -> str:
        """Do what the plan says. Gives the detail of a complete run; anything less raises."""
        operation = body["operation"]
        if operation == "create":
            return self._do_create(run, body)
        if operation == "start":
            return self._do_start(run, body)
        if operation in CAPTION_OPERATIONS:
            return self._do_captions(run, body)
        row, reasons = self._look_at_running(body)
        if reasons:
            raise Problem(f"Nothing was sent. {' '.join(reasons)}")
        if operation == "sample_now":
            return self._do_sample(run, row)
        if operation == "save_now":
            self._do_save(run, row, "")
            return "The checkpoint is complete."
        if body["save_first"]:
            self._do_save(run, row, NOT_STOPPED)
            self._look_before_stop(body)
        return self._do_stop(run, row)

    def _do_create(self, run: Run, body: dict) -> str:
        client: Client = self.client
        refuse_leftover(client.settings()["training"], body["name"])
        row = run.send(
            "create",
            lambda: client.create_job(body["name"], body["gpu_ids"], body["config"]),
        )
        run.record["result"]["job"] = self.job_handle(row["id"])
        return "The job was created and not started. plan_job_action plans its start."

    def _do_start(self, run: Run, body: dict) -> str:
        if blockers := self._look_at_start(body):
            raise Problem(f"Nothing was sent. {' '.join(blockers)}")
        job_id = self.store.get("job", body["job"])["id"]
        run.send("start", lambda: self.client.signal(job_id, "start"))
        try:
            row, others = self._start_rows(body)
        except Problem as exc:
            raise Problem(f"{NOT_RUN} {exc}") from None
        state = run.record["result"]["job_state"] = row.get("status")
        if state not in ("queued", "running"):
            raise Problem(f"{NOT_RUN} The job is {state} now.")
        if blockers := in_the_way(row, others, self.job_handle):
            raise Problem(f"{NOT_RUN} {' '.join(blockers)}")
        run.send("queue_start", lambda: self.client.run_queue(body["gpu_ids"]))
        return "The job is in its queue and the queue runs. Follow it with get_job."

    def _do_sample(self, run: Run, row: dict) -> str:
        run.send("sample_now", lambda: self.client.signal(row["id"], "sample_now"))
        if not self._wait(
            SAVE_SECONDS, lambda: not self._still_running(row).get("sample_now")
        ):
            raise Problem(
                "The trainer did not take the request within 10 minutes. It may still do so."
            )
        return "The trainer took the request. The pictures appear in view_samples."

    def _do_save(self, run: Run, row: dict, otherwise: str) -> None:
        """Ask for a checkpoint and wait until all of it is written."""
        folder = outputs.folder(self.client.settings()["training"], row["name"])
        before = self._saves(folder, row["name"])
        old_optimizer = mark(folder / "optimizer.pt")
        log = f"/api/jobs/{row['id']}/log"
        end = log_end(self.client.read(log))
        run.send("save_now", lambda: self.client.signal(row["id"], "save_now"))
        last: list = [None]

        def complete() -> int | None:
            """The new step, once two looks in a row find the same finished files."""
            now = self._still_running(row)
            saves = self._saves(folder, row["name"])
            new = [step for file, step in saves.items() if file not in before]
            # The trainer clears save_now, sets its status, and writes the optimizer last.
            if not new or now.get("save_now") or now.get("info") == SAVING:
                last[0] = None
                return None
            optimizer = mark(folder / "optimizer.pt")
            written = optimizer != old_optimizer and optimizer[1]
            # It trains on when that last write fails, and half a file can be left. The log is
            # read last, right before a stop.
            logged = optimizer_saved(
                read_since(self.client.read(log, offset=end)), max(new)
            )
            if logged is False:
                raise Ended(
                    "The trainer saved the weights and could not save its optimizer. Check the"
                    " free disk space."
                )
            seen = (saves, optimizer) if written and logged else None
            same, last[0] = seen is not None and seen == last[0], seen
            return max(new) if same else None

        try:
            step = self._wait(SAVE_SECONDS, complete)
        except Problem as exc:
            raise Problem(f"{exc}{otherwise}") from None
        if step is None:
            raise Problem(
                "No complete new checkpoint, weights and optimizer.pt, was confirmed"
                f" within 10 minutes.{otherwise} The trainer may still save."
            )
        run.record["result"]["saved_step"] = step

    def _look_before_stop(self, body: dict) -> None:
        """The save can take minutes, and the job may be another one or save again by now."""
        try:
            row, _ = self._look_at_running(body)
        except Problem as exc:
            raise Problem(f"The checkpoint is saved. {exc}{NOT_STOPPED}") from None
        if row.get("info") == SAVING:
            raise Problem(f"The checkpoint is saved. {IS_SAVING}{NOT_STOPPED}")

    def _saves(self, folder: Path, name: str) -> dict[tuple, int]:
        """The step of each step file, by a mark that changes when the file does."""
        found = outputs.checkpoints(folder, name)
        return {mark(c.path): c.step for c in found if c.step is not None}

    def _do_stop(self, run: Run, row: dict) -> str:
        run.send("stop", lambda: self.client.signal(row["id"], "stop"))

        def gone() -> bool:
            return outputs.alive(row.get("pid")) is False

        ended = self._wait(STOP_SECONDS, gone)
        now = attempt([], lambda: self.client.job(row["id"])) or {}
        run.record["result"]["job_state"] = now.get("status")
        if not ended:
            raise Problem(
                "The stop was sent, but the end of the job's process was not seen within 90"
                " seconds. Check list_jobs before you start anything on this GPU."
            )
        return "The job was stopped and its process is gone."

    # Waits

    def _still_running(self, planned: dict) -> dict:
        """The job's row now. Ended when the run that was planned is over."""
        row = self.client.job(planned["id"])
        same = row and row.get("pid") == planned.get("pid")
        if (
            not same
            or row.get("status") != "running"
            or outputs.alive(row.get("pid")) is False
        ):
            raise Ended("The job ended while this waited for the trainer.")
        return row

    def _wait(self, seconds: int, look) -> Any:
        """What look gives once it is true, or None after so many seconds."""
        until = self.clock() + seconds
        while True:
            try:
                if found := look():
                    return found
            except Ended:
                raise
            except Problem:
                pass  # one failed read says nothing about the job
            if self.clock() >= until:
                return None
            self.sleep(POLL_SECONDS)
