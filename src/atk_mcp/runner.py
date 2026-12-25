"""The Workbench: every tool is one of its methods."""

from .client import Client
from .history import History
from .jobs import Jobs
from .samples import Samples
from .status import Status
from .store import Store


class Workbench(Status, Jobs, Samples, History):
    def __init__(self, client: Client, store: Store):
        self.client = client
        self.store = store

    def job_handle(self, job_id: str) -> str:
        """The name a client uses for a job. The same job always has the same one."""
        return self.store.handle("job", {"id": job_id})
