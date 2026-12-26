"""Facts from a training's log and loss record. None of their text leaves this module."""

import re
from dataclasses import dataclass
from statistics import median
from typing import Any

from .client import Problem
from .outputs import naming

LOG_LIMIT = 5 * 1024**2  # bytes: the UI sends at most this much of the end of a log
LOSS = "loss/loss"
LOSS_NOTE = "Loss does not measure likeness. Compare samples or test pictures to choose a checkpoint."
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
EVENTS = {
    "tracebacks": re.compile(r"Traceback \(most recent call last\)"),
    "out_of_memory": re.compile(r"(?i:out of memory)|OutOfMemoryError|\bOOM\b"),
    # Not every "nan": captions and prompts can hold that word.
    "nan": re.compile(r"\bloss\b.{0,20}\bnan\b|\bhas nan\b", re.IGNORECASE),
    "saves": re.compile(r"Saved checkpoint to "),
}
SAVING = re.compile(r"Saving at step ([0-9]+)$")
# The file or folder that a line names, without its path.
WRITTEN = re.compile(
    r"(?:Saved checkpoint to|Removing old save:) (?:.*[/\\])?(?P<file>[^/\\]+)$"
)
# BaseSDTrainProcess.save writes the optimizer last, and goes on when that fails.
OPTIMIZER_SAVED = re.compile(r"Saved optimizer to (?:.*[/\\])?optimizer\.pt$")
OPTIMIZER_LOST = re.compile(r"Could not save optimizer$")
# With learnable SNR the trainer saves the weights first and then names this file instead.
SNR_FILE = "learnable_snr.json"


@dataclass(frozen=True)
class Log:
    lines: list[str]
    complete: bool  # False when the UI left out the beginning


def clean(text: str) -> list[str]:
    """Lines without colour codes; of a progress bar only what it showed last."""
    lines = (
        raw.rstrip("\r").rsplit("\r", 1)[-1] for raw in ANSI.sub("", text).split("\n")
    )
    return [line.rstrip() for line in lines if line.strip()]


def read_log(data: Any) -> Log | None:
    """The answer of /log, or None when the job has not written one."""
    text = data.get("log") if isinstance(data, dict) else None
    size = data.get("offset") if isinstance(data, dict) else None
    # With offset 0 and a text, the UI says that it could not read the file.
    if not isinstance(text, str) or type(size) is not int or (text and not size):
        raise Problem("AI Toolkit could not read this job's log.")
    return Log(clean(text), size <= LOG_LIMIT) if size else None


def events(log: Log) -> dict:
    """How many lines of the log report each kind of event."""
    counts = {
        name: sum(1 for line in log.lines if pattern.search(line))
        for name, pattern in EVENTS.items()
    }
    return counts | {"complete": log.complete}


def written_steps(log: Log, name: str) -> set[int]:
    """Steps of the job's checkpoints that this run finished saving, or removed as old ones."""
    pattern, steps, saving = naming(name), set(), None
    for line in log.lines:
        if started := SAVING.search(line):
            saving = int(started[1])
        elif written := WRITTEN.search(line):
            match = pattern.fullmatch(written["file"])
            if match and match["step"]:
                steps.add(int(match["step"]))
            elif written["file"] == SNR_FILE and saving is not None:
                steps.add(saving)
            saving = None
    return steps


def log_end(data: Any) -> int:
    """How many bytes the log has. The UI cuts a long text, but its offset is the file's size."""
    return data["offset"] if read_log(data) else 0


def read_since(data: Any) -> list[str]:
    """The lines of an answer to /log?offset=, which holds all that was written after it."""
    log = read_log(data)
    if data.get("reset") is not False:
        # Another log, or none: this is not what followed the offset.
        raise Problem("AI Toolkit could not continue reading this job's log.")
    return log.lines if log else []


def optimizer_saved(lines: list[str], step: int) -> bool | None:
    """Whether the save at this step wrote its optimizer. None while the log does not say.

    Any failure counts, wherever it stands: all saves write the same optimizer.pt, and the final
    save of a run follows without a step of its own.
    """
    if any(OPTIMIZER_LOST.search(line) for line in lines):
        return False
    saving = None
    for line in lines:
        if started := SAVING.search(line):
            saving = int(started[1])
        elif saving == step and OPTIMIZER_SAVED.search(line):
            return True
    return None


def loss_trend(data: Any) -> dict | None:
    """The training loss in the answer of /loss, or None when none was recorded."""
    unreadable = Problem("AI Toolkit sent a loss record that cannot be read.")
    series = data.get("series") if isinstance(data, dict) else None
    if not isinstance(series, dict):
        raise unreadable
    if LOSS not in series:
        return None
    try:
        points = list(zip(series[LOSS]["steps"], series[LOSS]["values"], strict=True))
        # A value that is not a number, such as NaN, arrives as null.
        known = [
            (int(step), float(value)) for step, value in points if value is not None
        ]
    except (KeyError, TypeError, ValueError, OverflowError):
        raise unreadable from None
    tenth = max(1, len(known) // 10)
    values = [value for _, value in known]
    enough = len(known) >= 2
    return {
        "points": len(known),
        "missing": len(points) - len(known),
        "first_step": known[0][0] if known else None,
        "last_step": known[-1][0] if known else None,
        "first_tenth_median": median(values[:tenth]) if enough else None,
        "last_tenth_median": median(values[-tenth:]) if enough else None,
        "note": LOSS_NOTE,
    }
