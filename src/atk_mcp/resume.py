"""Where a job would continue: the trainer loads the newest file in the job's folder."""

import glob
import json
import os
from dataclasses import dataclass
from pathlib import Path

from . import outputs
from .client import Problem
from .jobs import writes_to
from .recipe import number, process_of, section

HEADER_LIMIT = 16 * 1024**2
UNCERTAIN = (
    "The job's config does not confirm that the trainer writes to the folder that AI Toolkit's"
    " web UI reads, so it is unknown which step is saved."
)
UNREADABLE_FINAL = (
    "The step of the final file could not be read. The step shown is that of the newest step"
    " file, and the trainer may use the final file."
)
# get_latest_save_path passes over names with these parts, unless the job's own name has them.
OTHER_KINDS = ("_LoRA", "_refiner", "_t2i", "_cn")


@dataclass(frozen=True)
class Resume:
    mode: str | None  # first, resume, or None when that cannot be known
    step: int | None
    files: tuple  # the marks of all files that the trainer loads, to notice a change
    warnings: tuple[str, ...] = ()
    stray: str | None = None  # a file the trainer would load that is not the job's own


def mark(path: Path) -> tuple:
    """Changes whenever the file is written again."""
    try:
        found = path.stat()
    except FileNotFoundError:
        return (path.name, None, None)
    except OSError:
        raise Problem(outputs.UNREADABLE) from None
    return (path.name, found.st_size, found.st_mtime_ns)


def created(path: Path) -> int:
    """The time that the trainer sorts by."""
    try:
        return path.stat().st_ctime_ns
    except FileNotFoundError:
        return 0
    except OSError:
        raise Problem(outputs.UNREADABLE) from None


def stored_step(path: Path) -> int | None:
    """The step in a safetensors file's metadata: training_info, itself JSON, has it."""
    try:
        with path.open("rb") as file:
            length = int.from_bytes(file.read(8), "little")
            if not 0 < length <= HEADER_LIMIT:
                return None
            meta = section(json.loads(file.read(length)), "__metadata__")
        info = json.loads(meta.get("training_info"))
    except (OSError, TypeError, ValueError, RecursionError):
        return None
    step = info.get("step") if isinstance(info, dict) else None
    return step if type(step) is int and step >= 0 else None


def candidates(folder: Path, row: dict) -> set[Path]:
    """All that the trainer chooses the newest of: whatever starts with the job's name."""
    process, name = process_of(row), row["name"]
    # named_lora in BaseSDTrainProcess
    if process.get("embedding") or section(process, "adapter").get("train"):
        name += "_LoRA"
    passed_over = [part for part in OTHER_KINDS if part not in name]
    # It searches the whole path for these parts, and does not escape the name either.
    found = glob.glob(os.path.join(folder, f"{name}*"))
    return {Path(p) for p in found if not any(part in p for part in passed_over)}


def resume_of(row: dict, training: Path) -> Resume:
    """What the trainer finds when this job starts now (get_latest_save_path)."""
    folder = outputs.folder(training, row.get("name"))
    if not writes_to(row, folder):
        return Resume(None, None, (), (UNCERTAIN,))
    fixed = number(section(process_of(row), "train").get("start_step"))
    there = candidates(folder, row)
    found = sorted(
        (c for c in outputs.checkpoints(folder, row["name"]) if c.path in there),
        key=lambda c: (created(c.path), c.final, c.step or 0),
    )
    # The trainer loads it by its name alone, also without a checkpoint.
    optimizer = mark(folder / "optimizer.pt")
    others = there - {c.path for c in found}
    stray = max(others, key=created, default=None)
    if stray and found and created(stray) < created(found[-1].path):
        stray = None
    stray = stray and stray.name
    if not found:
        return Resume("first", fixed or 0, (optimizer,), stray=stray)
    newest, warnings = found[-1], ()
    step = newest.step
    if newest.final:
        step = stored_step(newest.path)
        if step is None:
            warnings = (UNREADABLE_FINAL,)
            step = next((c.step for c in reversed(found) if not c.final), None)
    if fixed is not None:
        step, warnings = fixed, ()
    # A two-stage model has two files per save, and the trainer loads both.
    files = sorted(
        c.path for c in found if (c.step, c.final) == (newest.step, newest.final)
    )
    marks = (*(mark(p) for p in files), optimizer)
    return Resume("resume", step, marks, warnings, stray)
