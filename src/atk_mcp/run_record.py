"""The record of one plan that runs: what was sent, and what came of it."""

import logging
from collections.abc import Callable
from typing import Any

from .client import Problem, Uncertain
from .store import Store

UNEXPECTED = "Unexpected response or local error. Check AI Toolkit's web UI."


class Partly(Problem):
    """An action was done in part. What came of it is known."""


class Run:
    """Stored before a request and after it, so that a crash in between never reads as unsent."""

    def __init__(self, store: Store, key: str, plan: dict, lock: str, warnings: list):
        self.store, self.key = store, key
        self.record: dict[str, Any] = {
            "state": "submitted",
            "plan": plan,
            "lock": lock,  # recovery looks at it to see whether the worker lives
            "requests": [],
            "warnings": warnings,
            "result": {},
            "detail": None,
        }
        self.save()

    def save(self) -> None:
        self.store.put(self.key, self.record)

    def send(self, name: str, request: Callable[[], Any]) -> Any:
        """Do one request that acts. Its intent is stored first; without that it is not sent."""
        entry = {"request": name, "outcome": "sent"}
        self.record["requests"].append(entry)
        try:
            self.save()
        except Problem:
            self.record["requests"].remove(entry)
            raise
        try:
            reply = request()
        except Uncertain:
            entry["outcome"] = "unknown"
            raise
        except Partly:
            entry["outcome"] = "partial"
            raise
        except Problem:
            entry["outcome"] = "refused"
            raise
        entry["outcome"] = "confirmed"
        self.save()
        return reply

    def work(self, act: Callable[["Run"], str]) -> None:
        """Run the action and store its last state. act gives the detail of a complete run."""
        try:
            self.record["state"] = "running"
            self.save()
            self.record.update(detail=act(self), state="complete")
        except Exception as exc:
            if not isinstance(exc, Problem):
                # Only the type: the text of an unexpected error can hold a path or a prompt.
                logging.getLogger(__name__).error(
                    "Experiment worker failed (%s)", type(exc).__name__
                )
            detail = str(exc) if isinstance(exc, Problem) else UNEXPECTED
            self.record.update(state=self._after_error(), detail=detail)
        self.save()

    def _after_error(self) -> str:
        outcomes = {r["outcome"] for r in self.record["requests"]}
        if outcomes & {"sent", "unknown"}:
            return "unknown"
        return "partial" if outcomes & {"confirmed", "partial"} else "failed"
