"""list_jobs, get_job and list_checkpoints: AI Toolkit's trainings as they are now."""

from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any

from pydantic import Field

from . import outputs
from .client import Problem
from .history import PageCursor, PageSize
from .recipe import (
    config_of,
    family,
    private_text,
    process_of,
    recipe,
    total_steps,
    word,
)
from .training_log import Log, events, loss_trend, read_log, written_steps

JobHandle = Annotated[
    str,
    Field(pattern=r"^job-[a-f0-9]{24}$", description="A job handle from list_jobs."),
]
ELSEWHERE = (
    "The job's config does not confirm that the trainer writes to the folder that AI Toolkit's"
    " web UI reads. Checkpoints may be elsewhere, so the deleted steps are unknown."
)
NO_LOG = "There is no log of this job, so the deleted steps are unknown."
DELETED_NOTE = (
    "deleted_steps had a checkpoint, by the log of the last run, and it is gone. AI Toolkit"
    " keeps only the newest max_step_saves_to_keep. Steps that only an earlier run mentions"
    " are not listed."
)


def attempt(problems: list[str], look: Callable[[], Any]) -> Any:
    """What look returns, or None with the reason added to problems."""
    try:
        return look()
    except Problem as exc:
        problems.append(str(exc))
        return None


def writes_to(row: dict, folder: Path) -> bool:
    """Whether the trainer surely writes this job's checkpoints to folder, under the job's name.

    Its folder is the process's training_folder and name; the files have the config's name. A
    relative training_folder starts at AI Toolkit's own folder, which we do not know.
    """
    process, name = process_of(row), config_of(row).get("name")
    training, own = process.get("training_folder"), process.get("name")
    own = name if own is None else own
    if not all(isinstance(value, str) for value in (training, own, name)):
        return False
    # A relative path never equals folder, which is absolute.
    return Path(training, own) == folder and name == row.get("name")


class Jobs:
    def list_jobs(self, limit: PageSize = 20, cursor: PageCursor | None = None) -> dict:
        """List AI Toolkit's jobs, newest first, with state, model family and progress. state is what AI Toolkit's web UI says. process_alive says whether a process with the job's number exists on this computer, so a job can be stopped while its process still runs; null means unknown. After a job has ended, another program can have the same number. For the next page pass next_cursor; new jobs never shift it."""
        rows = self.client.jobs()
        start = 0
        if cursor:
            start = self._position(cursor, rows) + 1
        shown = rows[start : start + limit]
        jobs = [self._summary(row) for row in shown]
        more = len(rows) > start + limit
        return {"jobs": jobs, "next_cursor": jobs[-1]["job"] if more else None}

    def get_job(self, job: JobHandle, include_text: bool = False) -> dict:
        """Show one job: state and progress as in list_jobs, its recipe, counts of events in its log and the loss trend. In the recipe, null means that the job does not set the value. Log counts are lines of the last run; complete is false when the beginning of a long log is missing. missing counts loss points without a number, such as NaN. The log or loss is null when there is none yet, or when it could not be read, and then problems says why. Prompts, trigger word, model name and AI Toolkit's status text are private and come only with include_text=true."""
        row = self._row(job)
        process, problems = process_of(row), []
        log = attempt(problems, lambda: self._log(row))
        loss = attempt(
            problems,
            lambda: loss_trend(self.client.read(f"/api/jobs/{row['id']}/loss")),
        )
        found = self._summary(row) | {
            "speed": row.get("speed_string") or None,
            "recipe": recipe(process),
            "log": events(log) if log else None,
            "loss": loss,
            "problems": problems,
        }
        if include_text:
            found["text"] = private_text(row, process)
        return found

    def list_checkpoints(self, job: JobHandle) -> dict:
        """List a job's checkpoint files that still exist, by step, with the final file last, and the steps whose checkpoint was deleted. AI Toolkit keeps only the newest ones while it trains. The step of the final file comes from its own metadata; it is null when that cannot be read, and saved_steps leaves it out. deleted_steps comes from the log of the last run; it is null when that cannot be known, and problems says why. log_complete is false when the beginning of a long log is missing, so more steps may have been deleted. This does not say which checkpoint is best."""
        row, problems = self._row(job), []
        folder = outputs.folder(self.client.settings()["training"], row.get("name"))
        # The log first: a save that ends in between is then not taken for a deleted one.
        log = attempt(problems, lambda: self._log(row))
        if log is None and not problems:
            problems.append(NO_LOG)
        found = outputs.checkpoints(folder, row["name"])
        saved = {c.step for c in found if c.step is not None}
        deleted = sorted(written_steps(log, row["name"]) - saved) if log else None
        if not writes_to(row, folder):
            deleted = None
            problems.append(ELSEWHERE)
        return {
            "job": job,
            "name": row["name"],
            "state": row.get("status"),
            "checkpoints": [
                {
                    "file": c.path.name,
                    "step": outputs.stored_step(c.path) if c.final else c.step,
                    "final": c.final,
                    "size_bytes": c.size,
                }
                for c in found
            ],
            "saved_steps": sorted(saved),
            "deleted_steps": deleted,
            "log_complete": log.complete if log else None,
            "problems": problems,
            "note": DELETED_NOTE,
        }

    def _position(self, cursor: str, rows: list[dict]) -> int:
        """Where the last job of the previous page is now."""
        try:
            last = self.store.get("job", cursor)["id"]
            return [row.get("id") for row in rows].index(last)
        except (Problem, ValueError):
            raise Problem("Invalid cursor. List again without a cursor.") from None

    def _row(self, job: str) -> dict:
        row = self.client.job(self.store.get("job", job)["id"])
        if row is None:
            raise Problem("AI Toolkit no longer has this job. List the jobs again.")
        return row

    def _log(self, row: dict) -> Log | None:
        return read_log(self.client.read(f"/api/jobs/{row['id']}/log"))

    def _summary(self, row: dict) -> dict:
        return {
            "job": self.job_handle(row.get("id")),
            "name": outputs.shown_name(row.get("name")),
            "type": word(row.get("job_type")),
            "state": row.get("status"),
            "gpu_ids": row.get("gpu_ids"),
            "family": family(process_of(row)),
            "step": row.get("step"),
            "total_steps": total_steps(row),
            "process_alive": outputs.alive(row.get("pid")),
            "created": row.get("created_at"),
        }
