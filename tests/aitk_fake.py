"""A synthetic AI Toolkit web UI, written from its route handlers (ui/src/app/api, 0.14.6).

It keeps jobs, queues and settings in memory and reads outputs from real files below `root`.
A route that this package must never call, or that the fake does not know, fails the test.
"""

import json
import os
import re
import subprocess
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import httpx

READ_ONLY_POSTS = {"/api/datasets/listImages", "/api/caption/getBatch"}
ACTING_GETS = re.compile(
    r"/api/jobs/[^/]+/(start|stop|save_now|sample_now|kill|delete|mark_stopped)"
    r"|/api/queue/[^/]+/(start|stop)"
)
SAMPLES = (".png", ".jpg", ".jpeg", ".webp", ".mp4", "mp3")
PICTURES = (
    *(".png", ".jpg", ".jpeg", ".webp", ".mp4", ".avi", ".mov", ".mkv", ".wmv"),
    *(".m4v", ".flv", ".mp3", ".wav", ".flac", ".ogg"),
)
ACTIVE = ("running", "queued", "stopping")
ACTIVE_CACHE_SECONDS = 5
LOG_TAIL_BYTES = 5 * 1024**2  # what a first or reset log read gives
READ_KEY = "made-up-read-key"  # opens pictures and files without the token


def answer(value, status=200) -> httpx.Response:
    # not json=value: httpx sends nothing for None, the UI sends null
    return httpx.Response(
        status,
        content=json.dumps(value),
        headers={"Content-Type": "application/json"},
    )


def page(status) -> httpx.Response:
    return httpx.Response(status, html="<!DOCTYPE html><html></html>")


def exists(pid) -> bool:
    try:
        os.kill(pid, 0)
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def end(process: subprocess.Popen):
    process.kill()
    process.wait()


def weights(step: int | None) -> bytes:
    """The start of a safetensors file as the trainer writes it, with the step in its metadata."""
    meta = {} if step is None else {"training_info": json.dumps({"step": step})}
    header = json.dumps({"__metadata__": meta}).encode()
    return len(header).to_bytes(8, "little") + header


def touch(folder: Path, *names: str):
    """Make small files with these names."""
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        (folder / name).write_bytes(b"x")


@dataclass
class Trainer:
    """The process of a running job, and how it reacts to the flags in its row."""

    process: subprocess.Popen
    saves: bool = True
    samples: bool = True
    # What becomes of optimizer.pt; the trainer goes on after a failed write. written, refused
    # (nothing is written) and cut (only the first chunk is) are what a disk can do. claimed and
    # empty log a success without a good file, and silent writes the file and logs nothing.
    # lost_at_end is a good save, and then the final save of the run, whose write is cut.
    optimizer: str = "written"
    lingers: bool = False  # a stop does not end it
    writing: Iterator | None = None  # a save that is being written


class Fake:
    def __init__(self, root: Path):
        self.root = root
        self.transport = httpx.MockTransport(self.handle)
        self.jobs: dict[str, dict] = {}  # by id
        self.queues: dict[str, dict] = {}  # by GPU list
        self.settings = {
            "HF_TOKEN": "",
            "TRAINING_FOLDER": str(root / "output"),
            "DATASETS_FOLDER": str(root / "datasets"),
            "MODELS_PATH": str(root / "models"),
        }
        self.token = ""  # AI_TOOLKIT_AUTH
        self.calls: list[tuple[str, str]] = []
        self.acts: list[str] = []
        self.gpus = [gpu(0)]
        self.archs: list[dict] = []  # {"id", "file", "mtimeMs", "code"}
        self.arch_errors: list[dict] = []  # {"id", "file", "error"}
        # by job id, then by metric: [(step, value or None), ...]
        self.losses: dict[str, dict[str, list[tuple[int, float | None]]]] = {}
        self.pid = os.getpid()  # what a job started by tick() gets: a live process
        self.trainers: dict[str, Trainer] = {}  # by job id
        self.cut_off: list[str] = []  # jobs that were stopped while they wrote a save
        self.on_act = None  # called with the path before a request that acts is done
        self._failure = None
        self._active = {}  # job type: (time, rows), as the UI caches only_active
        self._clock = 0

    # What tests use

    def fail_next(self, kind: Literal["timeout", "500", "html"]):
        """Spoil the next request that acts; reads before it are answered normally.

        timeout: the UI does the work and the reply is lost. 500 and html: nothing is done.
        """
        self._failure = kind

    def add_job(self, name, gpu_ids="0", config=None, **fields) -> dict:
        """A row as the database makes it, with its defaults."""
        self._clock += 1
        now = f"2026-01-01T00:{self._clock // 60:02}:{self._clock % 60:02}.000Z"
        job = {
            "id": str(uuid.uuid4()),
            "name": name,
            "gpu_ids": gpu_ids,
            "job_config": json.dumps(config, separators=(",", ":"), ensure_ascii=False),
            "created_at": now,
            "updated_at": now,
            "status": "stopped",
            "stop": False,
            "return_to_queue": False,
            "step": 0,
            "total_steps": None,
            "info": "",
            "speed_string": "",
            "queue_position": self._last_position(),
            "pid": None,
            "job_type": "train",
            "job_ref": None,
            "save_now": False,
            "sample_now": False,
        } | fields
        self.jobs[job["id"]] = job
        return job

    def tick(self):
        """One pass of ui/cron/actions/processQueue.ts."""
        for queue in sorted(self.queues.values(), key=lambda q: q["id"]):
            mine = [j for j in self.jobs.values() if j["gpu_ids"] == queue["gpu_ids"]]
            if not queue["is_running"]:
                for job in mine:
                    if job["status"] == "running":
                        job.update(return_to_queue=True, info="Stopping job...")
                continue
            if any(j["status"] in ("running", "stopping") for j in mine):
                continue
            waiting = [j for j in mine if j["status"] == "queued"]
            if waiting:
                min(waiting, key=lambda j: j["queue_position"]).update(
                    status="running",
                    stop=False,
                    return_to_queue=False,
                    info="Starting job...",
                    pid=self.pid,
                )
            else:
                queue["is_running"] = False

    def advance(self):
        """What the running trainers do in a moment (DiffusionTrainer.end_step_hook, on_error)."""
        for job_id, trainer in self.trainers.items():
            job = self.jobs[job_id]
            if trainer.process.poll() is not None:
                continue
            if job["stop"]:
                if not trainer.lingers:
                    end(trainer.process)
            elif trainer.writing:
                if next(trainer.writing, None) is None:
                    trainer.writing = None
            elif job["save_now"] and trainer.saves:
                job["save_now"] = False
                trainer.writing = self.write_save(job, trainer.optimizer)
                next(trainer.writing)
            elif job["sample_now"] and trainer.samples:
                job["sample_now"] = False

    def write_save(self, job, optimizer: str) -> Iterator[str]:
        """BaseSDTrainProcess.save in slow motion: the weights first, then the optimizer."""
        folder = Path(self.settings["TRAINING_FOLDER"]) / job["name"]
        weights = folder / f"{job['name']}_{job['step']:09}.safetensors"
        state = folder / "optimizer.pt"

        def log(text: str):
            with (folder / "log.txt").open("a", encoding="utf-8") as file:
                file.write(text)

        job["info"] = "Saving model"
        log(f"\nSaving at step {job['step']}\n")
        weights.write_bytes(b"half")
        yield "weights begun"
        weights.write_bytes(b"all of it")
        log(f"Saved checkpoint to {weights}\n")
        yield "weights done"
        yield "nothing to see"
        yield "still nothing"
        if optimizer in ("written", "cut", "silent"):
            state.write_bytes(b"half")
            yield "optimizer begun"
        if optimizer in ("written", "silent", "lost_at_end"):
            state.write_bytes(b"all of it")
        if optimizer == "empty":
            state.write_bytes(b"")
        if optimizer in ("refused", "cut"):
            log("[Errno 28] No space left on device\nCould not save optimizer\n")
        elif optimizer != "silent":
            log(f"Saved optimizer to {state}\n")
        if optimizer == "lost_at_end":
            log(f"Saved checkpoint to {folder / job['name']}.safetensors\n")
            state.write_bytes(b"half")
            log("[Errno 28] No space left on device\nCould not save optimizer\n")
        job["info"] = "Training"

    # The server

    def handle(self, request: httpx.Request) -> httpx.Response:
        method, path = request.method, request.url.path
        self.calls.append((method, path))
        words = request.headers.get("Authorization", "").split(" ")
        if self.token and (len(words) < 2 or words[1] != self.token):
            return answer({"error": "Unauthorized"}, 401)
        acts = (
            ACTING_GETS.fullmatch(path)
            if method == "GET"
            else path not in READ_ONLY_POSTS
        )
        if not acts:
            return self.route(method, path, request)
        self.acts.append(path)
        if self.on_act:
            self.on_act(path)
        failure, self._failure = self._failure, None
        if failure == "500":
            return answer({"error": "Failed to save training data"}, 500)
        if failure == "html":
            return page(200)
        reply = self.route(method, path, request)
        if failure == "timeout":
            raise httpx.ReadTimeout("timed out", request=request)
        return reply

    def route(self, method, path, request):
        params = dict(request.url.params)
        if method == "POST":
            posts = {
                "/api/jobs": self.save_job,
                "/api/datasets/listImages": self.list_images,
                "/api/caption/getBatch": self.captions,
            }
            if path in posts:
                return posts[path](json.loads(request.content))
        elif method == "GET":
            reads = {
                "/api/jobs": lambda: self.list_jobs(params),
                "/api/queue": lambda: answer(
                    {"queues": sorted(self.queues.values(), key=lambda q: q["gpu_ids"])}
                ),
                "/api/gpu": lambda: answer(
                    {"isMac": False, "hasNvidiaSmi": True, "gpus": self.gpus}
                ),
                "/api/settings": lambda: answer(self.settings),
                "/api/model_archs": lambda: answer(
                    {"modules": self.archs, "errors": self.arch_errors}
                ),
                "/api/datasets/list": self.list_datasets,
                "/api/auth": lambda: answer(
                    {"isAuthenticated": True}
                    | (
                        {"readKey": READ_KEY, "readKeyRefreshIn": 60}
                        if self.token
                        else {}
                    )
                ),
            }
            if path in reads:
                return reads[path]()
            if m := re.fullmatch(r"/api/queue/([^/]+)/start", path):
                return self.start_queue(m[1])
            if m := re.fullmatch(r"/api/jobs/([^/]+)/(log|loss|files|samples)", path):
                return self.output(m[1], m[2], params)
            if m := re.fullmatch(
                r"/api/jobs/([^/]+)/(start|stop|save_now|sample_now)", path
            ):
                return self.signal(m[1], m[2])
        raise AssertionError(f"Not a route this package may use: {method} {path}")

    # Jobs and queues

    def list_jobs(self, params):
        if params.get("id"):
            return answer(self.jobs.get(params["id"]))
        kind = params.get("job_type")
        # insertion order stands for created_at
        rows = [
            j for j in reversed(self.jobs.values()) if not kind or j["job_type"] == kind
        ]
        if params.get("only_active") == "true":
            made, cached = self._active.get(kind, (None, None))
            if made is None or time.monotonic() - made >= ACTIVE_CACHE_SECONDS:
                cached = [dict(j) for j in rows if j["status"] in ACTIVE]
                self._active[kind] = (time.monotonic(), cached)
            rows = cached
        return answer({"jobs": rows})

    def save_job(self, body):
        name, own = body.get("name"), body.get("id")
        if own and own not in self.jobs or not name or not body.get("gpu_ids"):
            return answer({"error": "Failed to save training data"}, 500)
        if any(j["name"] == name and j["id"] != own for j in self.jobs.values()):
            return answer({"error": "Job name already exists"}, 409)
        extra = {k: body[k] for k in ("job_ref", "job_type") if k in body}
        config = body.get("job_config")
        if not own:
            return answer(self.add_job(name, body["gpu_ids"], config, **extra))
        self.jobs[own].update(
            name=name,
            gpu_ids=body["gpu_ids"],
            job_config=json.dumps(config, separators=(",", ":"), ensure_ascii=False),
            **extra,
        )
        return answer(self.jobs[own])

    def signal(self, job_id, action):
        job = self.jobs.get(job_id)
        if job is None:
            # save_now and sample_now update without looking first, so the handler throws
            if action in ("save_now", "sample_now"):
                return page(500)
            return answer({"error": "Job not found"}, 404)
        if action in ("save_now", "sample_now"):
            job[action] = True
            return answer(job)
        before = dict(job)  # start and stop answer with the row they read first
        if action == "start":
            job.update(
                queue_position=self._last_position(),
                status="queued",
                stop=False,
                return_to_queue=False,
                info="Job queued",
            )
            self._queue(job["gpu_ids"], False)
        else:
            if job_id in self.trainers and self.trainers[job_id].writing:
                self.cut_off.append(job_id)
            job.update(stop=True, info="Stopping job...")
            if job["pid"] is not None and exists(job["pid"]):
                job.update(status="stopped", info="Job stopped")
        return answer(before)

    def start_queue(self, gpu_ids):
        before = dict(self._queue(gpu_ids, True))
        self.queues[gpu_ids]["is_running"] = True
        return answer(before)  # an existing row is answered as it was before

    def _queue(self, gpu_ids, running):
        new = {"id": len(self.queues) + 1, "gpu_ids": gpu_ids, "is_running": running}
        return self.queues.setdefault(gpu_ids, new)

    def _last_position(self):
        return max((j["queue_position"] for j in self.jobs.values()), default=0) + 1000

    # Files

    def output(self, job_id, kind, params):
        job = self.jobs.get(job_id)
        if job is None:
            return answer({"error": "Job not found"}, 404)
        folder = Path(self.settings["TRAINING_FOLDER"]) / job["name"]
        if kind == "log":
            return self.log(folder / "log.txt", params.get("offset"))
        if kind == "loss":
            return self.loss(job_id, int(params.get("since_step", 0)))
        if kind == "files":
            found = sorted(folder.glob("*.safetensors"))
            found += [p for p in [folder / "optimizer.pt"] if p.exists()]
            return answer(
                {"files": [{"path": str(p), "size": p.stat().st_size} for p in found]}
            )
        folder /= "samples"
        files = [p for p in folder.iterdir() if p.is_file()] if folder.is_dir() else []
        media = {p.stem for p in files if p.name.endswith(SAMPLES)}
        kept = [
            str(p)
            for p in files
            if p.name.endswith(SAMPLES) or p.suffix == ".txt" and p.stem not in media
        ]
        return answer({"samples": sorted(kept)})

    def log(self, path, offset):
        if not path.exists():
            return answer({"log": "", "offset": 0, "reset": True})
        data = path.read_bytes()
        reset = offset is None or int(offset) > len(data)
        start = max(0, len(data) - LOG_TAIL_BYTES) if reset else int(offset)
        text = data[start:].decode(errors="replace")
        if reset and start and "\n" in text:
            text = text.split("\n", 1)[1]  # the first line was cut
        return answer(
            {
                "log": text,
                "offset": len(data),
                "reset": reset,
            }
        )

    def loss(self, job_id, since):
        if job_id not in self.losses:
            return answer({"keys": [], "since_step": 0, "series": {}})
        series = {}
        for key, points in sorted(self.losses[job_id].items()):
            kept = sorted((p for p in points if p[0] >= since), key=lambda p: p[0])
            series[key] = {
                "steps": [step for step, _ in kept],
                "values": [value for _, value in kept],
            }
        return answer({"keys": list(series), "since_step": since, "series": series})

    def list_datasets(self):
        root = Path(self.settings["DATASETS_FOLDER"])
        root.mkdir(exist_ok=True)  # the UI does this too
        return answer(
            [p.name for p in root.iterdir() if p.is_dir() and p.name[0] != "."]
        )

    def list_images(self, body):
        root, name = Path(self.settings["DATASETS_FOLDER"]), body.get("datasetName")
        if not isinstance(name, str) or not name.strip():
            return answer({"error": "Invalid dataset name"}, 400)
        folder = Path(os.path.normpath(root / name))
        if folder.parent != root or folder == root:
            return answer({"error": "Invalid dataset name"}, 400)
        if not folder.exists():
            return answer({"error": f"Folder '{name}' not found"}, 404)
        images = []
        for path in folder.rglob("*"):
            parts = path.relative_to(folder).parts
            hidden = any(p.startswith(".") for p in parts) or "_controls" in parts[:-1]
            if path.is_file() and not hidden and path.suffix.lower() in PICTURES:
                images.append(str(path.relative_to(folder)))
        return answer({"root": f"{folder}{os.sep}", "images": sorted(images)})

    def captions(self, body):
        if not isinstance(body.get("imgPaths"), list):
            return answer({"error": "imgPaths must be an array"}, 400)
        root = Path(self.settings["DATASETS_FOLDER"])
        extension = (body.get("ext") or "txt").lstrip(".").strip() or "txt"
        found = {}
        for name in body["imgPaths"]:
            if not Path(os.path.normpath(name)).is_relative_to(root):
                continue
            path = Path(name).with_suffix("." + extension)
            found[name] = path.read_text("utf-8") if path.is_file() else ""
        return answer({"captions": found})


def gpu(index) -> dict:
    return {
        "index": index,
        "name": "Synthetic GPU",
        "driverVersion": "1.0",
        "temperature": 40,
        "utilization": {"gpu": 0, "memory": 0},
        "memory": {"total": 24576, "free": 24000, "used": 576},
        "power": {"draw": 20.0, "limit": 300.0},
        "clocks": {"graphics": 300, "memory": 400},
        "fan": {"speed": 0},
    }
