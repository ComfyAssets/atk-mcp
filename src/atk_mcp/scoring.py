"""score_samples: how much a job's samples look like the person in its training pictures.

atk_mcp has no face packages. score_helper.py runs with the person's own Python, on the CPU, and
sends back only similarities by opaque ids.
"""

import json
import os
import signal
import stat
import subprocess
import tempfile
import threading
import time
from contextlib import suppress
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from . import outputs, samples
from .client import Problem
from .config import NotSetUp, ScoreSetup, score_setup
from .datasets import RELATIVE, DatasetHandle, prompt_holds, scan
from .jobs import JobHandle, writes_to
from .recipe import config_of, items, process_of
from .recipe import prompts as job_prompts

HELPER = Path(__file__).with_name("score_helper.py")
SAMPLE_LIMIT, REFERENCE_LIMIT = 120, 24  # pictures
PICTURE_LIMIT = samples.PICTURE_LIMIT  # bytes of one file
SECONDS, SECONDS_PER_PICTURE = 60, 2
GRACE = 5  # seconds for a process to end
REPLY_LIMIT = 1024**2  # bytes
# What Python needs to start and to find its home; none of our settings.
KEPT = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR")
KEPT += ("SYSTEMROOT", "USERPROFILE", "LOCALAPPDATA", "TEMP", "TMP")

FAILURES = {
    "bad_request": "The scoring helper did not accept the request.",
    "imports": "The scoring code could not be loaded. Check that ATK_SCORE_PYTHON has the"
    " packages that KikoTools' likeness score needs, and that ATK_SCORE_SOURCE is a KikoTools"
    " checkout.",
    "models": "The face models in ATK_SCORE_MODELS could not be loaded.",
    "no_reference_faces": "No face was found in the training pictures that were tried, so there is"
    " nothing to compare with.",
}
FAILED = "The scoring helper failed."
# The labels of score_helper.py that are shown. Everything else is "other".
KINDS = ("import error", "file missing", "out of memory")
NOT_READABLE = "The scoring helper's answer cannot be read."
WHICH_DATASET = (
    "This job does not name one single folder in AI Toolkit's datasets folder to compare with."
    " Choose a dataset from list_datasets and give its handle."
)
NO_TRIGGER = (
    "The job has no trigger, so every prompt counts as one without it. Likeness cannot be told"
    " from bleed, and there are no leads."
)
NO_LIKENESS = "No scored picture of a prompt with the trigger shows a face, so there is no likeness."
NO_BLEED = (
    "No scored picture of a prompt without the trigger shows a face, so bleed and separation are"
    " unknown and there are no leads."
)
GONE_PROMPTS = (
    "The job no longer has some of the prompts, so it is unknown whether they held the trigger."
    " Their pictures count neither as likeness nor as bleed."
)
FIRST_SAMPLES = "The job has its own prompts for the first samples (first_sample), so step 0 was left out."
MIXED = (
    "A picture of a higher step is older than one of a lower step. The folder may hold samples of"
    " an earlier run, so the scores may mix runs."
)
CAVEATS = [
    "Training previews are one seed per prompt at preview settings.",
    "The references are the training pictures themselves, so this says nothing about new poses.",
    "A score is not a verdict.",
    "Look at the pictures of a lead with view_samples.",
]

Steps = Annotated[
    list[Annotated[int, Field(ge=0)]], Field(min_length=1, max_length=SAMPLE_LIMIT)
]
Found = dict[int, dict[int, Path]]  # step, prompt number, picture
Cell = tuple[int, int]  # step, prompt number

# -- the helper's answer

# A cosine similarity, with room for rounding.
Similarity = Annotated[float, Field(ge=-1.001, le=1.001, allow_inf_nan=False)]
Count = Annotated[int, Field(ge=0)]


class Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class References(Strict):
    used: Count
    no_face: Count
    unreadable: Count
    own_median: Similarity | None


class Lines(Strict):
    match: Similarity
    borderline: Similarity


class Reply(Strict):
    ok: bool
    references: References
    lines: Lines
    scores: dict[str, Similarity | None]
    unreadable: list[str]


def end(process: subprocess.Popen) -> None:
    """End the helper's whole group, also when the program we started has already ended.

    Only before that program is waited for: until then, no other group can get its number.
    """
    try:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
    except (ProcessLookupError, PermissionError):
        pass  # nothing is left to end


def start(setup: ScoreSetup, request: dict) -> subprocess.Popen:
    environment = {name: os.environ[name] for name in KEPT if name in os.environ}
    environment |= {"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "4"}
    # A file and not a pipe: a helper that does not read cannot block us.
    with tempfile.TemporaryFile() as sent:
        sent.write(json.dumps(request).encode())
        sent.seek(0)
        try:
            return subprocess.Popen(
                [str(setup.python), "-I", "-B", str(HELPER)],
                stdin=sent,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                env=environment,
                cwd=setup.source,
                start_new_session=True,
            )
        except OSError:
            raise Problem("ATK_SCORE_PYTHON could not be started.") from None


def ask(setup: ScoreSetup, request: dict, seconds: float) -> tuple[int, bytes]:
    """The helper's exit code and answer. It is ended when it is too slow or says too much."""
    deadline = time.monotonic() + seconds
    process, parts = start(setup, request), []

    def listen():
        with process.stdout as pipe:
            parts.append(pipe.read(REPLY_LIMIT + 1))

    # A thread, because a process that left the group can hold the pipe open for ever.
    listener = threading.Thread(target=listen, daemon=True)
    listener.start()
    listener.join(seconds)
    late = listener.is_alive()
    long = not late and len(parts[0]) > REPLY_LIMIT
    code = None
    if not late and not long:
        try:
            code = process.wait(max(0, deadline - time.monotonic()) + GRACE)
        except subprocess.TimeoutExpired:
            late = True
    if code is None:
        end(process)
        listener.join(GRACE)
        with suppress(subprocess.TimeoutExpired):
            process.wait(GRACE)
    if late:
        raise Problem(
            f"The scoring took longer than {seconds} s and was stopped. Choose fewer steps."
        )
    if long:
        raise Problem("The scoring helper's answer is too long, so it was stopped.")
    return code, parts[0]


def understood(code: int, data: bytes, ids: set[str]) -> Reply:
    """The answer, if it has the right form and is about exactly these pictures."""
    if code and not data.strip():
        raise Problem(f"The scoring helper ended with exit code {code}.")
    try:
        found = json.loads(data)
    except (ValueError, RecursionError):
        raise Problem(NOT_READABLE) from None
    if isinstance(found, dict) and found.get("ok") is False:
        text, kind = FAILURES.get(str(found.get("error")), FAILED), found.get("kind")
        if kind is not None:
            text += f" ({kind if kind in KINDS else 'other'})"
        raise Problem(text)
    try:
        reply = Reply.model_validate(found)
    except ValidationError:
        raise Problem(NOT_READABLE) from None
    answered = [*reply.scores, *reply.unreadable]
    if code or len(answered) != len(ids) or set(answered) != ids:
        raise Problem(NOT_READABLE)
    return reply


def similarities(
    setup: ScoreSetup, references: list[Path], images: dict[str, Path]
) -> Reply:
    request = {
        "source": str(setup.source),
        "detector": str(setup.detector),
        "adaface": str(setup.adaface),
        "references": [
            {"id": f"r{i}", "path": str(path)} for i, path in enumerate(references)
        ],
        "images": [{"id": name, "path": str(path)} for name, path in images.items()],
    }
    seconds = SECONDS + SECONDS_PER_PICTURE * (len(references) + len(images))
    return understood(*ask(setup, request, seconds), set(images))


def score_cells(
    setup: ScoreSetup, references: list[Path], jobs: list[tuple[Found, list[int]]]
) -> tuple[Reply, list[dict[Cell, float | None]]]:
    """One run of the helper for the chosen steps of each job, and the scores of each job.

    A picture that could not be read has no score there; None means that it shows no face.
    """
    cells = [
        (number, (step, prompt))
        for number, (found, steps) in enumerate(jobs)
        for step in steps
        for prompt in found[step]
    ]
    images = {
        f"s{i}": jobs[number][0][step][prompt]
        for i, (number, (step, prompt)) in enumerate(cells)
    }
    reply, scores = similarities(setup, references, images), [{} for _ in jobs]
    for i, (number, cell) in enumerate(cells):
        if f"s{i}" in reply.scores:
            scores[number][cell] = reply.scores[f"s{i}"]
    return reply, scores


# -- which pictures


def usable(path: Path) -> bool:
    """A plain file, not a link, and not too large."""
    try:
        about = path.lstat()
    except OSError:
        return False
    return stat.S_ISREG(about.st_mode) and about.st_size <= PICTURE_LIMIT


def references_in(folder: Path) -> list[Path]:
    """At most REFERENCE_LIMIT pictures of the dataset, evenly spread by file name."""
    found = [path for path in map(Path, scan(folder)[0]) if usable(path)]
    if not found:
        raise Problem("This dataset has no pictures that can be used.")
    return samples.spread(found, REFERENCE_LIMIT)


def trained_on(process: dict, root: Path) -> Path:
    """The folder of the job's only dataset, if it is certain and inside the datasets folder."""
    if not root.is_absolute():
        raise Problem(RELATIVE)
    datasets = items(process, "datasets")
    only = datasets[0] if len(datasets) == 1 else None
    # The trainer prefers dataset_path, and splits a list of folders into several datasets.
    if not isinstance(only, dict) or only.get("dataset_path") is not None:
        raise Problem(WHICH_DATASET)
    try:
        folder = Path(only.get("folder_path"))
        # The datasets folder itself may be behind a link. The job can have either path.
        base = root if folder.is_relative_to(root) else root.resolve()
        below = folder.relative_to(base).parts
        if not below or ".." in below:
            raise ValueError
        place = base
        for part in below:
            place /= part
            if place.is_symlink():
                raise ValueError
        if not folder.is_dir():
            raise ValueError
    except (OSError, RuntimeError, TypeError, ValueError):
        raise Problem(WHICH_DATASET) from None
    return folder


def amount(found: Found, steps: list[int]) -> int:
    return sum(len(found[step]) for step in steps)


def sampled(row: dict, training: Path) -> tuple[Found, int, list[str]]:
    """The job's usable sample pictures, the number of others, and what is doubtful about them."""
    folder = outputs.folder(training, row.get("name"))
    problems = [] if writes_to(row, folder) else [samples.ELSEWHERE]
    there = samples.index(folder / "samples")
    if samples.mixes_runs(there):
        problems.append(MIXED)
    if process_of(row).get("first_sample") is not None and there.pop(0, None):
        problems.append(FIRST_SAMPLES)
    good = {
        step: {prompt: path for prompt, path in cells.items() if usable(path)}
        for step, cells in there.items()
    }
    found = {step: cells for step, cells in good.items() if cells}
    if not found:
        raise Problem(" ".join([samples.NO_PICTURES, *problems]))
    return found, amount(there, list(there)) - amount(found, list(found)), problems


def fitting(found: Found, wanted: list[int] | None) -> list[int]:
    """The caller's steps, or as many evenly spread ones as the limit allows."""
    every = list(found)
    steps = samples.chosen("steps", wanted, every) or every
    if amount(found, steps) <= SAMPLE_LIMIT:
        return steps
    if not wanted:
        # Each step has at least one picture, so more steps than the limit never fit.
        for number in range(min(len(every), SAMPLE_LIMIT), 1, -1):
            steps = samples.spread(every, number)
            if amount(found, steps) <= SAMPLE_LIMIT:
                return steps
    raise Problem(
        f"One call scores at most {SAMPLE_LIMIT} pictures. Choose fewer steps."
    )


# -- the numbers


def triggered(row: dict, prompts: list[int]) -> dict[int, bool | None]:
    """Whether the trainer sampled each prompt with the trigger; None when the job lost it."""
    process, name = process_of(row), config_of(row).get("name")
    trigger, texts = process.get("trigger_word"), job_prompts(process)
    if not isinstance(trigger, str) or not trigger.strip():
        return dict.fromkeys(prompts, False)
    return {
        prompt: prompt_holds(texts[prompt], trigger, str(name))
        if prompt < len(texts)
        else None
        for prompt in prompts
    }


def shown(similarity: float | None) -> float | None:
    """A similarity as a score. Adding zero turns -0.0 into 0.0."""
    return None if similarity is None else round(similarity * 100, 1) + 0.0


def mean(values: list[float | None]) -> float | None:
    """The mean over the pictures with a face."""
    faces = [value for value in values if value is not None]
    return sum(faces) / len(faces) if faces else None


def step_row(step: int, here: dict[int, float | None], kinds: dict) -> dict:
    likeness, bleed = (
        shown(mean([score for prompt, score in here.items() if kinds[prompt] is kind]))
        for kind in (True, False)
    )
    known = likeness is not None and bleed is not None
    return {
        "step": step,
        "likeness": likeness,
        "bleed": bleed,
        "separation": round(likeness - bleed, 1) + 0.0 if known else None,
        "pictures": len(here),
        "no_face": sum(score is None for score in here.values()),
    }


def leads(rows: list[dict], match: float) -> list[int]:
    """The steps with the highest separation among those that look like the person."""
    good = [
        row
        for row in rows
        if row["separation"] is not None and row["likeness"] >= match
    ]
    best = max((row["separation"] for row in good), default=None)
    return [row["step"] for row in good if row["separation"] == best]


def table(scores: dict[Cell, float | None], steps: list[int], kinds: dict) -> dict:
    """The scores by step and by prompt. A picture that could not be read is in neither."""
    rows = [
        step_row(step, {p: s for (at, p), s in scores.items() if at == step}, kinds)
        for step in steps
    ]
    prompts = [
        {
            "prompt": prompt,
            "triggered": kind,
            "scores": [
                {"step": step, "score": shown(scores[step, prompt])}
                for step in steps
                if (step, prompt) in scores
            ],
        }
        for prompt, kind in kinds.items()
    ]
    return {"steps": rows, "prompts": prompts}


def doubts(row: dict, rows: list[dict], kinds: dict) -> list[str]:
    """What keeps these scores from saying what they should."""
    trigger = process_of(row).get("trigger_word")
    if not isinstance(trigger, str) or not trigger.strip():
        return [NO_TRIGGER]
    found = [GONE_PROMPTS] if None in kinds.values() else []
    for name, text in (("likeness", NO_LIKENESS), ("bleed", NO_BLEED)):
        if all(row[name] is None for row in rows):
            found.append(text)
    return found


def not_scored(count: int) -> list[str]:
    """What is said about sample files without a score, if there are any."""
    if not count:
        return []
    return [
        f"{count} sample file(s) were not scored: not a readable still picture, or"
        f" larger than {PICTURE_LIMIT // 1024**2} MiB."
    ]


def shown_lines(reply: Reply) -> dict:
    return {name: shown(line) for name, line in reply.lines.model_dump().items()}


def shown_references(reply: Reply) -> dict:
    found = reply.references.model_dump()
    return found | {"own_median": shown(found["own_median"])}


class Scoring:
    def score_samples(
        self,
        job: JobHandle,
        dataset: DatasetHandle | None = None,
        steps: Steps | None = None,
    ) -> dict:
        """Score how much the faces in a job's samples look like the person in its training pictures, on the CPU. It can take minutes. For each step: likeness is the mean score of the prompts with the job's trigger, bleed that of the prompts without it, and separation is likeness minus bleed. A score is a face similarity times 100; null means that there was no face or no such prompt, and no_face counts the pictures without one. lines has the scores for a match and a borderline match. references.own_median is what the training pictures score against each other: the ceiling to compare with. leads are the steps with the highest separation among those whose likeness reaches the match line; it can be empty. Without dataset it compares with the dataset the job trained on; give a handle from list_datasets when the job does not name one. One call scores at most 120 pictures: without steps, a long run is thinned evenly and steps_left_out lists the rest. scored is false when the optional set-up is missing, and detail says which setting. Tell the person the caveats and problems, and show the pictures of a lead with view_samples. No prompt text, picture or path is returned."""
        row = self._row(job)
        try:
            setup = score_setup()
        except NotSetUp as exc:
            return {"job": job, "scored": False, "detail": str(exc)}
        folders = self.client.settings()
        found, unused, problems = sampled(row, folders["training"])
        chosen = fitting(found, steps)
        source = (
            self._dataset_folder(dataset)
            if dataset
            else trained_on(process_of(row), folders["datasets"])
        )
        reply, (scores,) = score_cells(setup, references_in(source), [(found, chosen)])
        kinds = triggered(row, sorted({p for step in chosen for p in found[step]}))
        scored = table(scores, chosen, kinds)
        problems += not_scored(unused + len(reply.unreadable))
        lines = shown_lines(reply)
        return {
            "job": job,
            "name": row["name"],
            "scored": True,
            **scored,
            "steps_left_out": [] if steps else sorted(set(found) - set(chosen)),
            "references": {"dataset": dataset or "of the job"}
            | shown_references(reply),
            "lines": lines,
            "leads": leads(scored["steps"], lines["match"]),
            "problems": problems + doubts(row, scored["steps"], kinds),
            "caveats": CAVEATS,
        }
