"""list_datasets, and the counts of a dataset that a plan shows and checks."""

import os
from pathlib import Path
from typing import Annotated, Any

from pydantic import Field

from .client import Problem
from .recipe import word

DatasetHandle = Annotated[
    str,
    Field(
        pattern=r"^ds-[a-f0-9]{24}$", description="A dataset handle from list_datasets."
    ),
]
# What the trainer loads for an image model, and what other models can use.
PICTURES = (".jpg", ".jpeg", ".png", ".webp")
OTHERS = (
    *(".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v", ".flv"),
    *(".mp3", ".wav", ".flac", ".ogg"),
)
CAPTION_BATCH = 500  # pictures per request, so that no answer gets near the size limit
RELATIVE = "AI Toolkit's datasets folder is a relative path. Set an absolute one in its settings."
UNREADABLE = "The datasets folder cannot be read. Check its permissions."
GONE = "This dataset is gone. List the datasets again."


def named(text: str, name: str) -> str:
    """A text of the config after the trainer put the job's name in it (preprocess_config)."""
    return text.replace("[name]", name)


def prompt_holds(prompt: str, trigger: str | None, name: str) -> bool:
    """Whether the trainer samples this prompt with the trigger in its positive text."""
    if not trigger:
        return False
    trigger = named(trigger, name)
    text = named(prompt, name).replace("[trigger]", trigger)
    # Then it cuts off the options, such as --n with a negative prompt (GenerateImageConfig).
    return trigger.strip() in text.split("--")[0]


def caption_holds(caption: str, trigger: str) -> bool:
    """The same for a caption file. In it, both placeholders stand for the trigger."""
    return any(t in caption for t in (trigger, "[trigger]", "[name]"))


def scan(folder: Path) -> tuple[list[str], int, int]:
    """The pictures, the number of other files and of linked sub-folders.

    As the trainer's loader does it: it skips hidden files and _controls, and it does not follow
    a linked folder. The UI's own list does, so that list is not used.
    """
    pictures, others, linked = [], 0, 0

    def stop(error: OSError):
        raise error

    try:
        for root, folders, files in os.walk(folder, onerror=stop):
            folders[:] = [f for f in folders if not f.startswith(".")]
            links = [f for f in folders if os.path.islink(os.path.join(root, f))]
            linked += sum(f != "_controls" for f in links)
            if os.path.basename(root) == "_controls":
                continue
            shown = [f for f in files if not f.startswith(".")]
            pictures += [
                os.path.join(root, f) for f in shown if f.lower().endswith(PICTURES)
            ]
            others += sum(f.lower().endswith(OTHERS) for f in shown)
    except OSError:
        raise Problem(UNREADABLE) from None
    return sorted(pictures), others, linked


def place(root: Path, name: Any) -> Path:
    """The dataset's folder: a real folder directly in the datasets folder."""
    if not root.is_absolute():
        raise Problem(RELATIVE)
    if not isinstance(name, str) or name in ("", ".", "..") or set(name) & set("/\\\0"):
        raise Problem("This dataset's name is not the name of one folder.")
    folder = root / name
    try:
        if folder.is_symlink():
            raise Problem(
                "This dataset is a link to another folder, so it is not used."
            )
        if not folder.is_dir():
            raise Problem(GONE)
    except OSError:
        raise Problem(UNREADABLE) from None
    return folder


class Datasets:
    def list_datasets(self) -> dict:
        """List the datasets in AI Toolkit's datasets folder by name, with the number of pictures. other_files are videos and sound, which a training of an image model ignores. linked_folders are sub-folders that are links: the trainer does not read them, so their pictures are not counted. plan_new_training takes the handle in dataset and counts the captions. Pictures, captions and folder paths are not shown. A dataset that is a link to another folder is left out, and problems says so."""
        root = self.client.settings()["datasets"]
        if not root.is_absolute():
            # Asking for the list would make the UI create the folder.
            raise Problem(RELATIVE)
        if not root.is_dir():
            raise Problem(
                "AI Toolkit's datasets folder was not found on this computer."
            )
        names = self.client.read("/api/datasets/list")
        if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
            raise Problem("AI Toolkit sent a list of datasets that cannot be read.")
        found, problems = [], []
        for name in sorted(names, key=str.casefold):
            try:
                folder = place(root, name)
            except Problem as exc:
                problems.append(f"{name}: {exc}")
                continue
            pictures, others, linked = scan(folder)
            found.append(
                {
                    "dataset": self.store.handle("ds", {"name": name}),
                    "name": name,
                    "pictures": len(pictures),
                    "other_files": others,
                    "linked_folders": linked,
                }
            )
        return {"datasets": found, "problems": problems}

    def _dataset_folder(self, dataset: str) -> Path:
        name = self.store.get("ds", dataset)["name"]
        return place(self.client.settings()["datasets"], name)

    def _count(self, folder: Path, extension: Any, trigger: str | None) -> dict:
        """What a plan says about a dataset. Without a trigger nobody looks for it: null."""
        extension = word(str(extension).lstrip("."))
        if extension is None:
            raise Problem("The caption file extension cannot be used.")
        pictures, others, linked = scan(folder)
        captions = self._captions(pictures, extension)
        with_trigger = None
        if trigger:
            with_trigger = sum(caption_holds(text, trigger) for text in captions)
        return {
            "pictures": len(pictures),
            "other_files": others,
            "with_caption": len(captions),
            "without_caption": len(pictures) - len(captions),
            "linked_folders": linked,
            "captions_with_trigger": with_trigger,
        }

    def _captions(self, pictures: list[str], extension: str) -> list[str]:
        """The captions that hold text. The UI gives an empty one for a missing file."""
        found = []
        for start in range(0, len(pictures), CAPTION_BATCH):
            part = pictures[start : start + CAPTION_BATCH]
            body = {"imgPaths": part, "ext": extension}
            answer = self.client.ask("/api/caption/getBatch", body)
            texts = answer.get("captions") if isinstance(answer, dict) else None
            if not isinstance(texts, dict):
                raise Problem("AI Toolkit sent captions that cannot be read.")
            found += [texts.get(p) for p in part]
        return [t for t in found if isinstance(t, str) and t.strip()]
