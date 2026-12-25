"""The Workbench: every tool is one of its methods."""

import time
import uuid

from .client import Client
from .datasets import Datasets
from .grants import GRANTS, enabled
from .history import History
from .jobs import Jobs
from .models import Models
from .new_training import NewTraining
from .samples import Samples
from .status import Status
from .store import Store

PLAN_SECONDS = 15 * 60


class Workbench(Status, Jobs, Samples, Models, Datasets, NewTraining, History):
    def __init__(self, client: Client, store: Store):
        self.client = client
        self.store = store

    def job_handle(self, job_id: str) -> str:
        """The name a client uses for a job. The same job always has the same one."""
        return self.store.handle("job", {"id": job_id})

    def preview(self, body: dict) -> dict:
        """Store a plan and say how to name it, how long it lasts and what it needs to run.

        The record is {"body": body, "expires": unix time}. The body has an operation of GRANTS
        and a binding.
        """
        key = f"plan-{uuid.uuid4().hex}"
        expires = int(time.time()) + PLAN_SECONDS
        grant = GRANTS[body["operation"]]
        self.store.put(key, {"body": body, "expires": expires})
        return {
            "plan_id": key,
            "expires_unix": expires,
            "needs_grant": grant,
            "granted": grant in enabled(),
        }
