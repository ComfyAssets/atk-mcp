import pytest
from aitk_fake import Fake

from atk_mcp.client import Client
from atk_mcp.runner import Workbench
from atk_mcp.store import Store


def job_config(name: str) -> dict:
    """A finished LoRA training as the UI's form writes it. All of it is invented."""
    process = {
        "type": "diffusion_trainer",
        "training_folder": "output",
        "device": "cuda",
        "trigger_word": "oldtrigger",
        "network": {"type": "lora", "linear": 32, "linear_alpha": 32},
        "save": {"save_every": 250, "max_step_saves_to_keep": 2, "push_to_hub": False},
        "datasets": [{"folder_path": "/invented/pictures", "resolution": [512, 768]}],
        "train": {"steps": 1000, "lr": 0.0001, "optimizer": "adamw8bit"},
        "model": {"name_or_path": "invented/model", "arch": "flex1"},
        "sample": {"samples": [{"prompt": "a photo of oldtrigger in a garden"}]},
    }
    return {"job": "extension", "config": {"name": name, "process": [process]}}


class Lab:
    """One Workbench on one synthetic AI Toolkit, with one finished job."""

    def __init__(self, root, fake: Fake, client: Client):
        self.root, self.fake, self.client = root, fake, client
        self.workbench = Workbench(client, Store(client.url))
        fake.queues["0"] = {"id": 1, "gpu_ids": "0", "is_running": False}
        self.job("j1", "mabel", status="completed", step=1000, total_steps=1000)
        self.done_job = self.workbench.job_handle("j1")

    def job(self, job_id: str, name: str, **fields) -> dict:
        return self.fake.add_job(name, config=job_config(name), id=job_id, **fields)


@pytest.fixture
def fake(tmp_path):
    return Fake(tmp_path)


@pytest.fixture
def client(fake):
    # Both given, so nothing comes from the developer's own settings.
    return Client("http://127.0.0.1:8675", "", fake.transport)


@pytest.fixture
def lab(tmp_path, fake, client, monkeypatch):
    monkeypatch.setenv("ATK_STATE", str(tmp_path / "state"))
    monkeypatch.delenv("ATK_ENABLE", raising=False)
    return Lab(tmp_path, fake, client)
