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
# What the trainer loads for an image model. The UI's list also has videos and sound.
PICTURES = (".jpg", ".jpeg", ".png", ".webp")
CAPTION_BATCH = 500  # pictures per request, so that no answer gets near the size limit
PLACEHOLDERS = ("[trigger]", "[name]")  # the trainer puts the trigger there
RELATIVE = "AI Toolkit's datasets folder is a relative path. Set an absolute one in its settings."
UNREADABLE = "AI Toolkit sent a list of pictures that cannot be read."
GONE = "This dataset is gone. List the datasets again."


def holds(text: str, trigger: str | None) -> bool:
    """Whether the trainer finds the trigger in this text."""
    return bool(trigger) and any(t in text for t in (trigger, *PLACEHOLDERS))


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
        raise Problem("The datasets folder cannot be read.") from None
    return folder


class Datasets:
    def list_datasets(self) -> dict:
        """List the datasets in AI Toolkit's datasets folder by name, with the number of pictures. other_files are videos and sound, which a training of an image model ignores. plan_new_training takes the handle in dataset and counts the captions. Pictures, captions and folder paths are not shown. A dataset that is a link to another folder is left out, and problems says so."""
        root = self.client.settings()["datasets"]
        if not root.is_absolute():
            # Asking for the list would make the UI create the folder.
            raise Problem(RELATIVE)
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
            pictures, others = self._files(folder)
            found.append(
                {
                    "dataset": self.store.handle("ds", {"name": name}),
                    "name": name,
                    "pictures": len(pictures),
                    "other_files": others,
                }
            )
        return {"datasets": found, "problems": problems}

    def _dataset_folder(self, dataset: str) -> Path:
        name = self.store.get("ds", dataset)["name"]
        return place(self.client.settings()["datasets"], name)

    def _files(self, folder: Path) -> tuple[list[str], int]:
        """The full paths of the pictures, and the number of other files."""
        body = {"datasetName": folder.name}
        answer = self.client.ask("/api/datasets/listImages", body)
        root = answer.get("root") if isinstance(answer, dict) else None
        names = answer.get("images") if isinstance(answer, dict) else None
        if (
            not isinstance(root, str)
            or os.path.normpath(root) != os.path.normpath(folder)
            or not isinstance(names, list)
            or not all(isinstance(n, str) for n in names)
        ):
            raise Problem(UNREADABLE)
        pictures = [root + n for n in names if n.lower().endswith(PICTURES)]
        return pictures, len(names) - len(pictures)

    def _count(self, folder: Path, extension: Any, trigger: str | None) -> dict:
        """What a plan says about a dataset. Without a trigger nobody looks for it: null."""
        extension = word(str(extension).lstrip("."))
        if extension is None:
            raise Problem("The caption file extension cannot be used.")
        pictures, others = self._files(folder)
        captions = self._captions(pictures, extension)
        with_trigger = sum(holds(text, trigger) for text in captions)
        return {
            "pictures": len(pictures),
            "other_files": others,
            "with_caption": len(captions),
            "without_caption": len(pictures) - len(captions),
            "captions_with_trigger": with_trigger if trigger else None,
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
