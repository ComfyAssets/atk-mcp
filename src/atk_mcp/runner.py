"""The Workbench: every tool is one of its methods."""

import logging
import secrets
import threading
import time
from typing import Annotated

from filelock import Timeout
from pydantic import Field

from .actions import JobActions
from .caption_check import CaptionCheck
from .caption_edit import CaptionEdit
from .caption_restore import CaptionRestore
from .client import Client, Problem
from .compare import Compare
from .datasets import Datasets
from .grants import GRANTS, enabled
from .history import History
from .jobs import Jobs
from .models import Models
from .new_training import NewTraining
from .run_record import Run
from .samples import Samples
from .scoring import Scoring
from .status import Status
from .store import (
    CAPTION_OPERATIONS,
    UNAVAILABLE,
    UNKNOWN,
    WORKER,
    StorageError,
    Store,
)

PLAN_SECONDS = 15 * 60
PlanHandle = Annotated[
    str,
    Field(pattern=r"^plan-[a-f0-9]{24}$", description="The plan_id of a plan."),
]
ExperimentHandle = Annotated[
    str,
    Field(
        pattern=r"^exp-[a-f0-9]{24}$",
        description="An experiment_id from run_experiment or list_experiments.",
    ),
]
# What a record shows of its plan. The config stays out: it holds prompts and paths.
SHOWN = ("operation", "job", "name", "gpu_ids", "save_first")
SHOWN += ("dataset", "edit", "restores")
# A training must not start while its captions are written, so these share one lock.
SHARED_LOCK = CAPTION_OPERATIONS | {"create", "start"}


def busy(reasons: list[str]) -> dict:
    """Nothing was sent and nothing was recorded, so the plan can still be run."""
    detail = f"Nothing was sent. {' '.join(reasons)}"
    return {"state": "busy", "detail": detail}


class Workbench(
    Status,
    Jobs,
    Samples,
    Scoring,
    Compare,
    Models,
    Datasets,
    CaptionCheck,
    CaptionEdit,
    CaptionRestore,
    NewTraining,
    JobActions,
    History,
):
    def __init__(self, client: Client, store: Store):
        self.client = client
        self.store = store
        # The waits of a worker. Tests replace both.
        self.clock, self.sleep = time.monotonic, time.sleep

    def job_handle(self, job_id: str) -> str:
        """The name a client uses for a job. The same job always has the same one."""
        return self.store.handle("job", {"id": job_id})

    def preview(self, body: dict) -> dict:
        """Store a plan and say how to name it, how long it lasts and what it needs to run.

        The record is {"body": body, "expires": unix time}. The body has an operation of GRANTS
        and a binding.
        """
        # 96 random bits. A longer one looks like a key, and secret filters remove it.
        key = f"plan-{secrets.token_hex(12)}"
        expires = int(time.time()) + PLAN_SECONDS
        grant = GRANTS[body["operation"]]
        self.store.put(key, {"body": body, "expires": expires})
        return {
            "plan_id": key,
            "expires_unix": expires,
            "needs_grant": grant,
            "granted": grant in enabled(),
        }

    def run_experiment(self, plan_id: PlanHandle) -> dict:
        """Run one plan that the person approved. This is the only tool that changes something in AI Toolkit or in caption files, and only what ATK_ENABLE allows. It checks first that nothing changed since the plan, then works in the background: poll get_experiment with the experiment_id. Each request is sent at most once. Running the same plan_id again only reads its record, also after unknown, partial or failed. busy means that nothing was sent, and the same plan_id can be run again until it expires."""
        plan = self.store.get("plan", plan_id)
        key = plan_id.replace("plan-", "exp-", 1)
        if done := self._recorded(key):
            return done
        body = plan["body"]
        grant = GRANTS[body["operation"]]
        if grant not in enabled():
            raise Problem(
                f"This is not enabled. The person has to add {grant} to ATK_ENABLE."
            )
        name = WORKER if body["operation"] in SHARED_LOCK else body["job"]
        lock = self.store.lock(name)
        try:
            lock.acquire()
        except Timeout:
            return self._recorded(key) or busy(
                ["Another plan is running. Wait for it."]
            )
        except OSError:
            raise StorageError(UNAVAILABLE) from None
        started = False
        try:
            # Another server may have run it before we had the lock.
            if done := self._recorded(key):
                return done
            if time.time() >= plan["expires"]:
                raise Problem("This plan has expired. Plan again.")
            warnings, reasons = self.check_plan(body)
            if reasons:
                return busy(reasons)
            shown = {k: body[k] for k in SHOWN if k in body}
            run = Run(self.store, key, shown, name, warnings)
            first = self._view(key, run.record)
            threading.Thread(
                target=self._work, args=(run, body, lock), name=key, daemon=True
            ).start()
            started = True
            return first
        finally:
            if not started:
                lock.release()

    def get_experiment(self, experiment_id: ExperimentHandle) -> dict:
        """Read the record of a plan that was run. state is submitted or running while it works; complete when the result was seen; partial when only a part was done; failed when AI Toolkit refused or was not reached, so nothing was changed; and unknown when a request was sent and its outcome is not known: look in AI Toolkit's web UI, it is never sent again. requests lists what was sent, in order. A stop that saves first can take more than ten minutes. A caption run that ended early lists the img- ids that are done and remaining, or, when it is unknown, those that are as planned now."""
        found = self._recorded(experiment_id)
        if found is None:
            raise Problem(UNKNOWN)
        return found

    def _recorded(self, key: str) -> dict | None:
        record = self.store.get("exp", key, optional=True)
        if record and record.get("state") in ("submitted", "running"):
            # Its worker may have died after this server started.
            self.store.recover()
            record = self.store.get("exp", key)
        return record and self._view(key, record)

    def _view(self, key: str, record: dict) -> dict:
        shown = {k: v for k, v in record.items() if k != "lock"}
        operation = (record.get("plan") or {}).get("operation")
        if record.get("state") == "unknown" and operation in CAPTION_OPERATIONS:
            shown["result"] = record.get("result", {}) | self._captions_now(key)
        return {"experiment_id": key} | shown

    def _work(self, run: Run, body: dict, lock) -> None:
        try:
            run.work(lambda run: self.act(run, body))
        except StorageError:
            # The record stays active, and recovery turns it into unknown.
            logging.getLogger(__name__).error("The end of a run could not be stored")
        finally:
            lock.release()
