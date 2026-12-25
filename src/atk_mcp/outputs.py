"""What a training left in its output folder, and whether its process still runs."""

import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .client import Problem

UNREADABLE = "The job's output folder cannot be read. Check its permissions."


@dataclass(frozen=True)
class Checkpoint:
    path: Path
    step: int | None
    size: int  # bytes
    final: bool  # written at the end of the run, without a step in its name


def folder(training: Path, name: Any) -> Path:
    """Where AI Toolkit keeps this job's output. The folder may not exist yet."""
    if not training.is_absolute():
        # The UI resolves it against its own working folder, which we do not know.
        raise Problem(
            "AI Toolkit's training folder is a relative path. Set an absolute one in its settings."
        )
    if (
        not isinstance(name, str)
        or name in ("", ".", "..")
        or re.search(r"[/\\\0]", name)
    ):
        raise Problem("This job's name is not the name of one folder.")
    found = training / name
    try:
        if not training.is_dir():
            raise Problem(
                "AI Toolkit's training folder was not found on this computer."
            )
        if found.is_symlink():
            raise Problem("The job's output folder is a link, so it is not used.")
    except OSError:
        raise Problem(UNREADABLE) from None
    return found


def naming(name: str) -> re.Pattern:
    """Matches the whole name of a checkpoint of this job; the groups are step and extension.

    The trainer writes <name>_<step>.safetensors, with zeros up to 9 digits, and
    <name>.safetensors at the end. A named LoRA adds _LoRA, a two-stage model writes two files
    per save, and a full model in the diffusers format is a folder without the extension.
    """
    return re.compile(
        rf"{re.escape(name)}(?:_LoRA)?(?:_(?P<step>[0-9]{{9}}|[1-9][0-9]{{9,}}))?"
        r"(?:(?:_high_noise|_low_noise)?(?P<extension>\.safetensors))?"
    )


def checkpoints(folder: Path, name: str) -> list[Checkpoint]:
    """The saved weights by step, the final ones last."""
    pattern = naming(name)
    found = []
    try:
        for path in folder.iterdir() if folder.is_dir() else ():
            match = pattern.fullmatch(path.name)
            if not match or path.is_dir() == bool(match["extension"]):
                continue
            step = int(match["step"]) if match["step"] else None
            try:
                found.append(Checkpoint(path, step, size(path), step is None))
            except FileNotFoundError:
                continue  # a running trainer removed it just now
    except OSError:
        raise Problem(UNREADABLE) from None
    return sorted(found, key=lambda c: (c.final, c.step or 0, c.path.name))


def size(path: Path) -> int:
    if path.is_dir():
        return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return path.stat().st_size


def alive(pid: Any) -> bool | None:
    """Whether a process with this number exists; None when that cannot be known."""
    # On Windows os.kill(pid, 0) ends the process. Zero and below name groups of processes.
    if sys.platform == "win32" or type(pid) is not int or pid <= 0:
        return None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except (OSError, OverflowError):
        return None
    return True
