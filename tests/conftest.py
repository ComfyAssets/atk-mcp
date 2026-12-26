import json
import subprocess
import sys
import threading
from functools import cached_property
from pathlib import Path

import presets
import pytest
from aitk_fake import Fake, Trainer, end, touch
from PIL import Image

from atk_mcp import scoring
from atk_mcp.client import Client
from atk_mcp.runner import Workbench
from atk_mcp.store import Store

# Configs that do not confirm where the trainer writes: changes to the process, and the config's
# name, where None keeps the job's own.
UNCERTAIN = [
    ({"training_folder": "/invented/other"}, None),
    ({"training_folder": "output"}, None),  # relative to a folder we cannot know
    ({"training_folder": None}, None),
    ({"name": "other"}, None),
    ({"name": "<job>"}, "other"),  # the right folder, but files with another name
    ({}, "other"),
]

# The dataset of the caption tests, by picture.
CAPTIONS = {
    "a": "zetxil in a red hat",
    "b": "zetxil, red hat, garden\n",
    "c": "zetxil on a hill",
    "d": None,
}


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


def picture(path: Path, color="#336699", size=(64, 48), **options):
    """Write a small made-up picture. The extension names the format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, **options)


class Lab:
    """One Workbench on one synthetic AI Toolkit, with one finished job.

    It saved at 250, 500 and 750, kept the newest two, and wrote the final file without a step.
    """

    def __init__(self, root, fake: Fake, client: Client):
        self.root, self.fake, self.client = root, fake, client
        self.processes: list[subprocess.Popen] = []
        self.training, self.datasets = root / "output", root / "datasets"
        self.now = 0.0  # what the workbench's waits take for the time
        self.workbench = self.new_workbench()
        fake.archs = presets.payload()["modules"]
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

    def misplace(self, job_id: str, process: dict, name: str | None):
        """Apply one of UNCERTAIN to a job."""
        row = self.fake.jobs[job_id]
        if process.get("name") == "<job>":
            process = process | {"name": row["name"]}
        self.configure(job_id, **process)
        config = json.loads(row["job_config"])
        config["config"]["name"] = name or row["name"]
        row["job_config"] = json.dumps(config)

    def log(self, text: str, job_id: str = "j1"):
        folder = self.training / self.fake.jobs[job_id]["name"]
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "log.txt").write_text(text, "utf-8")

    def loss(self, metric: str, steps: list, values: list, job_id: str = "j1"):
        points = list(zip(steps, values, strict=True))
        self.fake.losses.setdefault(job_id, {})[metric] = points

    # Actions

    def new_workbench(self) -> Workbench:
        """What a server has after a start. Its waits move the lab's clock instead of waiting."""
        found = Workbench(self.client, Store(self.client.url))
        found.clock, found.sleep = lambda: self.now, self.pass_time
        return found

    def pass_time(self, seconds: float):
        self.now += seconds
        self.fake.advance()

    def edit_config(self, job_id: str, path: str, value):
        part, name = path.split(".")
        self.configure(job_id, **{part: {name: value}})

    def process(self) -> subprocess.Popen:
        """A live process that is not the test's own."""
        found = subprocess.Popen(["sleep", "600"])
        self.processes.append(found)
        return found

    def running(self, job_id: str, step: int, last_save: int | None, **trainer):
        """Make this a running job with one step file, or none."""
        name = self.fake.jobs[job_id]["name"]
        folder = self.training / name
        for path in folder.glob("*.safetensors"):
            path.unlink()
        if last_save is not None:
            touch(folder, f"{name}_{last_save:09}.safetensors", "optimizer.pt")
        process = self.process()
        self.fake.trainers[job_id] = Trainer(process, **trainer)
        self.set(job_id, status="running", step=step, pid=process.pid, info="Training")

    def plan_action(self, action: str, job: str | None = None, **args) -> str:
        got = self.workbench.plan_job_action(job or self.done_job, action, **args)
        return got["plan_id"]

    def run(self, plan_id: str) -> dict:
        """Run a plan and wait for its worker. Gives the last state."""
        got = self.workbench.run_experiment(plan_id)
        if "experiment_id" not in got:
            return got
        for thread in threading.enumerate():
            if thread.name == got["experiment_id"]:
                thread.join(20)
                assert not thread.is_alive()
        return self.workbench.get_experiment(got["experiment_id"])

    # New trainings

    def dataset(self, name: str, captions: dict[str, str | None]) -> str:
        """Add pictures to a dataset, each with its caption or without one. Gives the handle."""
        folder = self.datasets / name
        touch(folder, *(f"{stem}.jpg" for stem in captions))
        for stem, caption in captions.items():
            if caption is not None:
                (folder / f"{stem}.txt").write_text(caption, "utf-8")
        return self.workbench.store.handle("ds", {"name": name})

    @cached_property
    def pictures(self) -> str:
        """The dataset that plan_new uses: three pictures, each with a good caption."""
        captions = {n: f"zetxil in a garden {n}" for n in ("one", "two", "three")}
        return self.dataset("mabel", captions)

    def plan_new(self, **args) -> dict:
        """plan_new_training with a valid name, dataset, trigger and prompts filled in."""
        valid = {
            "name": "fresh",
            "dataset": self.pictures,
            "trigger": "zetxil",
            "prompts": ["zetxil in a garden", "a red kite"],
        }
        return self.workbench.plan_new_training(**valid | args)

    def stored(self, plan_id: str) -> dict:
        """The body of a stored plan."""
        return self.workbench.store.get("plan", plan_id)["body"]

    # Samples. Only tests that ask for the long job have it.

    @cached_property
    def long_job(self) -> str:
        """A job of 3000 steps with sample pictures of two prompts at 0, 250, ..., 3000."""
        self.job("j9", "longrun", status="completed", step=3000)
        prompts = [{"prompt": "a red kite"}, {"prompt": "a blue boat"}]
        self.configure("j9", train={"steps": 3000}, sample={"samples": prompts})
        for step in range(0, 3001, 250):
            for prompt in (0, 1):
                picture(self.sample(step, prompt))
        return self.workbench.job_handle("j9")

    @property
    def samples(self) -> Path:
        return self.training / "longrun" / "samples"

    def sample(self, step: int, prompt: int, extension: str = "jpg") -> Path:
        """Where the trainer puts this picture: <milliseconds>__<step>_<prompt>.<extension>"""
        made = 1766700000000 + step * 1000 + prompt
        return self.samples / f"{made}__{step:09}_{prompt}.{extension}"

    def remove_sample(self, step: int, prompt: int):
        assert self.long_job
        self.sample(step, prompt).unlink()

    def remove_all_samples(self):
        assert self.long_job
        for path in self.samples.iterdir():
            path.unlink()

    def samples_as_video(self):
        """What a video model leaves: animated WebP files."""
        self.remove_all_samples()
        frame = Image.new("RGB", (32, 32), "red")
        rest = [Image.new("RGB", (32, 32), "blue")]
        for step in range(0, 3001, 250):
            path = self.sample(step, 0, "webp")
            frame.save(path, save_all=True, append_images=rest, duration=60)

    def prompt_files(self, kind: str):
        """Prompt text beside the pictures: the same at each step, changed at 2000, or none."""
        assert self.long_job
        for path in list(self.samples.glob("*.jpg")) if kind != "none" else ():
            later = kind == "changed" and "_000002000_" in path.name
            text = f"text {path.stem[-1]}{' edited' if later else ''}"
            path.with_suffix(".txt").write_text(text, "utf-8")


class Faces:
    """One small dataset, and short ways to plan and run edits on it."""

    def __init__(self, lab):
        self.lab, self.handle = lab, lab.dataset("faces", CAPTIONS)
        self.folder = lab.datasets / "faces"

    def plan(self, operation="replace", **args) -> dict:
        if operation == "replace":
            args = {"find": "red", "replace_with": "blue"} | args
        return self.lab.workbench.plan_caption_edit(self.handle, operation, **args)

    def run(self, **args) -> dict:
        return self.lab.run(self.plan(**args)["plan_id"])

    def text(self, stem: str) -> str:
        return (self.folder / f"{stem}.txt").read_bytes().decode()

    def files(self) -> dict[str, bytes]:
        found = [p for p in self.folder.rglob("*") if p.is_file()]
        return {str(p.relative_to(self.folder)): p.read_bytes() for p in found}

    def use(self, status="running", **config):
        """A job that has this folder as its dataset."""
        self.lab.job("j5", "other", status=status)
        dataset = {"folder_path": str(self.folder)} | config
        self.lab.configure("j5", datasets=[dataset], trigger_word=None)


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
    found = Lab(tmp_path, fake, client)
    yield found
    for process in found.processes:
        end(process)


@pytest.fixture
def grant(monkeypatch):
    return lambda *names: monkeypatch.setenv("ATK_ENABLE", ",".join(names))


@pytest.fixture
def score_source(tmp_path, monkeypatch) -> Path:
    """The optional set-up of the likeness scores, with the stand-in for the helper."""
    source, models = tmp_path / "source", tmp_path / "models"
    touch(source / "kikotools/tools/likeness_score", "logic.py")
    touch(models, "det_10g.onnx", "adaface_vit_base_webface4m.safetensors")
    monkeypatch.setenv("ATK_SCORE_PYTHON", sys.executable)
    monkeypatch.setenv("ATK_SCORE_SOURCE", str(source))
    monkeypatch.setenv("ATK_SCORE_MODELS", str(models))
    fake = Path(__file__).with_name("fake_score_helper.py")
    monkeypatch.setattr(scoring, "HELPER", fake)
    return source


@pytest.fixture
def faces(lab, grant):
    grant("captions")
    return Faces(lab)
