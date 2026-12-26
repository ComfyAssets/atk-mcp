"""get_status: what AI Toolkit is doing now, and what this server may do."""

from collections.abc import Callable
from typing import Any

from . import outputs
from .client import NeedsToken, Problem
from .grants import enabled
from .recipe import total_steps

READ_TIMEOUT = 10  # seconds per request: a status must not hang on a UI that hangs


def rows(data: Any, key: str) -> list[dict]:
    found = data.get(key) if isinstance(data, dict) else None
    if not isinstance(found, list) or not all(isinstance(r, dict) for r in found):
        raise Problem(f"AI Toolkit sent a list of {key} that cannot be read.")
    return found


def part(row: dict, name: str) -> dict:
    value = row.get(name)
    return value if isinstance(value, dict) else {}


def gpu(row: dict) -> dict:
    memory = part(row, "memory")
    return {
        "index": row.get("index"),
        "name": row.get("name"),
        "memory_used_mib": memory.get("used"),
        "memory_total_mib": memory.get("total"),
        "utilization_percent": part(row, "utilization").get("gpu"),
        "temperature_c": row.get("temperature"),
    }


def gpus_of(data: Any) -> list[dict]:
    """The UI answers 200 with an empty list and an error when it cannot read the GPUs."""
    if isinstance(data, dict) and data.get("error"):
        # Not its text: that can hold a path.
        raise Problem("AI Toolkit could not read the GPU figures.")
    return [gpu(row) for row in rows(data, "gpus")]


class Status:
    def get_status(self) -> dict:
        """Check that AI Toolkit's web UI answers, and list its GPUs, its queues (one per GPU list, with the number of waiting jobs), its active jobs (running, queued or stopping) and the operations ATK_ENABLE allows. A part that could not be read is null, never empty, and problems says why. GPU figures may be five seconds old."""
        reachable, problems = True, []
        gpus = queues = active = None
        try:
            self._look("auth")
        except Problem as exc:
            reachable = isinstance(exc, NeedsToken)
            problems.append(str(exc))
        else:

            def attempt(look: Callable[[], list[dict]]) -> list[dict] | None:
                try:
                    return look()
                except Problem as exc:
                    problems.append(str(exc))
                    return None

            gpus = attempt(lambda: gpus_of(self._look("gpu")))
            jobs = attempt(lambda: self.client.jobs(active=True, timeout=READ_TIMEOUT))
            if jobs is not None:
                active = [self._active(job) for job in jobs]
                queues = attempt(lambda: self._queues(jobs))
        return {
            "reachable": reachable,
            "problems": problems,
            "gpus": gpus,
            "queues": queues,
            "active_jobs": active,
            "grants": sorted(enabled()),
        }

    def _look(self, name: str) -> Any:
        return self.client.read(f"/api/{name}", timeout=READ_TIMEOUT)

    def _queues(self, jobs: list[dict]) -> list[dict]:
        waiting = [j.get("gpu_ids") for j in jobs if j.get("status") == "queued"]
        return [
            {
                "gpu_ids": queue.get("gpu_ids"),
                "running": bool(queue.get("is_running")),
                "waiting": waiting.count(queue.get("gpu_ids")),
            }
            for queue in rows(self._look("queue"), "queues")
        ]

    def _active(self, job: dict) -> dict:
        # The row's info text is left out: it can hold an error with a path.
        return {
            "job": self.job_handle(job.get("id")),
            "name": outputs.shown_name(job.get("name")),
            "state": job.get("status"),
            "gpu_ids": job.get("gpu_ids"),
            "step": job.get("step"),
            "total_steps": total_steps(job),
        }
