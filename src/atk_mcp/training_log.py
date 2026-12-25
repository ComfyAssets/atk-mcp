"""Facts from a training's log and loss record. None of their text leaves this module."""

import re
from dataclasses import dataclass
from statistics import median
from typing import Any

from .client import Problem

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
# The step in the name of a saved or removed file or folder, at the end of the line.
STEP = re.compile(r"_([0-9]{9,})(?:_high_noise|_low_noise)?(?:\.[a-z]+)?$")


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


def written_steps(log: Log) -> set[int]:
    """Steps that had a checkpoint: this run finished saving it, or removed it as an old one."""
    steps, saving = set(), None
    for line in log.lines:
        if started := SAVING.search(line):
            saving = int(started[1])
        elif "Saved checkpoint to " in line:
            named = STEP.search(line)
            step = int(named[1]) if named else saving
            if step is not None:
                steps.add(step)
            saving = None
        elif "Removing old save: " in line and (named := STEP.search(line)):
            steps.add(int(named[1]))
    return steps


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
