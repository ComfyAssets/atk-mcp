import json
from pathlib import Path

import pytest
from aitk_fake import Fake, touch

from atk_mcp.client import Client
from atk_mcp.runner import Workbench
from atk_mcp.store import Store


def job_config(name: str, training: Path) -> dict:
    """A finished LoRA training as the UI's form writes it. All of it is invented."""
    process = {
        "type": "diffusion_trainer",
        "training_folder": str(training),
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


def saved(folder, name: str, step: int | None) -> str:
    """What the trainer prints when it saves. The file of the end of a run has no step."""
    before = "" if step is None else f"\nSaving at step {step}\n"
    number = "" if step is None else f"_{step:09}"
    return f"{before}Saved checkpoint to {folder / name}{number}.safetensors\n"


class Lab:
    """One Workbench on one synthetic AI Toolkit, with one finished job.

    It saved at 250, 500 and 750, kept the newest two, and wrote the final file without a step.
    """

    def __init__(self, root, fake: Fake, client: Client):
        self.root, self.fake, self.client = root, fake, client
        self.training = root / "output"
        self.workbench = Workbench(client, Store(client.url))
        fake.queues["0"] = {"id": 1, "gpu_ids": "0", "is_running": False}
        self.job("j1", "mabel", status="completed", step=1000, total_steps=1000)
        self.done_job = self.workbench.job_handle("j1")
        folder = self.training / "mabel"
        touch(
            folder,
            *("mabel_000000500.safetensors", "mabel_000000750.safetensors"),
            *("mabel.safetensors", "optimizer.pt"),
        )
        removed = f"Removing old save: {folder}/mabel_000000250.safetensors\n"
        steps = [saved(folder, "mabel", step) for step in (250, 500, 750, None)]
        self.log("".join([*steps[:3], removed, steps[3]]))

    def job(self, job_id: str, name: str, **fields) -> dict:
        config = job_config(name, self.training)
        return self.fake.add_job(name, config=config, id=job_id, **fields)

    def set(self, job_id: str, **fields):
        self.fake.jobs[job_id].update(fields)

    def configure(self, job_id: str, **parts):
        """Change parts of a job's process, one level deep. A part that is not a dict is replaced."""
        row = self.fake.jobs[job_id]
        config = json.loads(row["job_config"])
        process = config["config"]["process"][0]
        for name, value in parts.items():
            both = isinstance(value, dict) and isinstance(process.get(name), dict)
            process[name] = process[name] | value if both else value
        row["job_config"] = json.dumps(config)

    def log(self, text: str, job_id: str = "j1"):
        folder = self.training / self.fake.jobs[job_id]["name"]
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "log.txt").write_text(text, "utf-8")

    def loss(self, metric: str, steps: list, values: list, job_id: str = "j1"):
        points = list(zip(steps, values, strict=True))
        self.fake.losses.setdefault(job_id, {})[metric] = points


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
