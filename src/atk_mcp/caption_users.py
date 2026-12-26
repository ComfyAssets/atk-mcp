"""Which jobs use a dataset's folder, and the triggers they know for it.

The trainer reads a caption when it loads the picture, so also in the middle of a training
(data_loader.LazyFileList). A caption job writes the files itself.
"""

import os
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from . import outputs
from .client import ACTIVE
from .matching import as_trained
from .recipe import config_of, items

# Settings that name the folder. A relative one starts from a place that we do not know.
FOLDERS = ("folder_path", "dataset_path", "path_to_caption")
UNCLEAR = (
    "may use this dataset: its config cannot be read, or it names a list of files or a folder"
    " that is not found here."
)


def texts(value: Any, name: str = "") -> Iterator[tuple[str, str]]:
    """Every text in a part of a config, with the name of its setting."""
    if isinstance(value, str):
        yield name, value
    elif isinstance(value, dict):
        for key, inner in value.items():
            yield from texts(inner, key)
    elif isinstance(value, list):
        for inner in value:
            yield from texts(inner, name)


def reads(part: Any, folder: Path) -> bool | None:
    """Whether a part of a config names the folder, one inside it or one around it.

    None when it names a list of files, which can hold pictures of any folder and is not opened
    here, or a folder that cannot be found from here.
    """
    here, unclear = Path(os.path.realpath(folder)), False
    for name, text in texts(part):
        if not text or "\0" in text:
            continue
        if not os.path.isabs(text):
            unclear |= name in FOLDERS
            continue
        there = Path(os.path.realpath(text))
        if there.is_relative_to(here) or here.is_relative_to(there):
            return True
        # The trainer reads anything that is not a folder as a list (_scan_source).
        unclear |= name in FOLDERS and not os.path.isdir(there)
    return None if unclear else False


def parts_of(row: dict) -> list | None:
    """The parts of a job's config that can name a dataset. None when it cannot be read."""
    processes = items(config_of(row), "process")
    if not processes or not all(isinstance(p, dict) for p in processes):
        return None
    if row.get("job_type") != "train":
        return processes
    return [dataset for p in processes for dataset in items(p, "datasets")]


def users(
    folder: Path, rows: list[dict], job_handle: Callable[[str], str]
) -> list[str]:
    """Why the captions of this folder cannot be changed now."""
    found = []
    for row in rows:
        state = row.get("status")
        # The web UI writes stopped as soon as it has asked the trainer to stop.
        lingers = state == "stopped" and outputs.alive(row.get("pid"))
        if state not in ACTIVE and not lingers:
            continue
        parts = parts_of(as_trained(row))
        used = None if parts is None else reads(parts, folder)
        if used is False:
            continue
        name = outputs.shown_name(row.get("name")) or job_handle(row.get("id"))
        doing = "is stopped, but its process still exists" if lingers else f"is {state}"
        uses = "uses this dataset." if used else UNCLEAR
        found.append(f"The job {name} {doing} and {uses}")
    return found


def triggers(folder: Path, rows: list[dict]) -> set[str]:
    """The triggers of all jobs that have this folder as a dataset, also of old ones."""
    found = set()
    for row in map(as_trained, rows):
        for process in items(config_of(row), "process"):
            if not isinstance(process, dict):
                continue
            for dataset in items(process, "datasets"):
                if isinstance(dataset, dict) and reads(dataset, folder):
                    found |= {process.get("trigger_word"), dataset.get("trigger_word")}
    return {t.strip() for t in found if isinstance(t, str) and t.strip()}
