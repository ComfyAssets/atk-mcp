"""Where a job would continue: the trainer loads the newest file in the job's folder."""

import json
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


@dataclass(frozen=True)
class Resume:
    mode: str | None  # first, resume, or None when that cannot be known
    step: int | None
    files: tuple  # the marks of all files of that checkpoint, to notice a change
    warnings: tuple[str, ...] = ()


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


def resume_of(row: dict, training: Path) -> Resume:
    """What the trainer finds when this job starts now (get_latest_save_path)."""
    folder = outputs.folder(training, row.get("name"))
    if not writes_to(row, folder):
        return Resume(None, None, (), (UNCERTAIN,))
    fixed = number(section(process_of(row), "train").get("start_step"))
    found = sorted(
        outputs.checkpoints(folder, row["name"]),
        key=lambda c: (created(c.path), c.final, c.step or 0),
    )
    if not found:
        return Resume("first", fixed or 0, ())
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
    return Resume("resume", step, tuple(mark(p) for p in files), warnings)
