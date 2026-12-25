"""get_status: what AI Toolkit is doing now, and what this server may do."""

from collections.abc import Callable
from typing import Any

from .client import NeedsToken, Problem
from .grants import enabled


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


class Status:
    def get_status(self) -> dict:
        """Check that AI Toolkit's web UI answers, and list its GPUs, its queues (one per GPU list, with the number of waiting jobs), its active jobs (running, queued or stopping) and the operations ATK_ENABLE allows. A part that could not be read is null, never empty, and problems says why. GPU figures may be five seconds old."""
        reachable, problems = True, []
        gpus = queues = active = None
        try:
            self.client.read("/api/auth")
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

            gpus = attempt(lambda: [gpu(r) for r in rows(self._look("gpu"), "gpus")])
            jobs = attempt(lambda: self.client.jobs(active=True))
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
        return self.client.read(f"/api/{name}")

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
            "name": job.get("name"),
            "state": job.get("status"),
            "gpu_ids": job.get("gpu_ids"),
            "step": job.get("step"),
            "total_steps": job.get("total_steps"),
        }
