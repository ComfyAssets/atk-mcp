"""plan_caption_restore: undo what one caption run wrote, and nothing else."""

from typing import Annotated

from pydantic import Field

from .caption_backup import DAMAGED, check_backup, earlier
from .caption_edit import captions, check_editable
from .caption_files import ImageId, Look, look
from .client import Problem
from .store import CAPTION_OPERATIONS

NAMED = 20  # pictures in a message
OTHER_FOLDER = (
    "This dataset is another folder now than the one that the run changed, so nothing is put"
    " back into it."
)

UNPROVEN = (
    "The dataset folder could not be proven to be the one that the run changed: its number is"
    " the same and its disk's number is not. It may be the same folder after a restart of the"
    " computer, or a copy on another disk."
)


def some(ids: list[str]) -> str:
    more = f" and {len(ids) - NAMED} more" if len(ids) > NAMED else ""
    return f"{', '.join(ids[:NAMED])}{more}"


def written(record: dict, changes: list[dict]) -> tuple[list[dict], set[str]]:
    """The changes that a run wrote or may have written, and the files of the second kind.

    A run writes in the order of its plan, so two counts are enough.
    """
    result = record.get("result", {})
    sure = result.get("written", 0)
    touched = changes[: sure + result.get("uncertain", 0)]
    if not touched:
        raise Problem("This run wrote no caption, so there is nothing to undo.")
    return touched, {c["file"] for c in touched[sure:]}


def folder_doubt(planned: list[int], now: list[int]) -> list[str]:
    """Nothing for the same device and inode. A Problem for another inode.

    A device number can change when the computer restarts, so another one proves nothing.
    """
    if planned[1] != now[1]:
        raise Problem(OTHER_FOLDER)
    return [] if planned[0] == now[0] else [UNPROVEN]


class CaptionRestore:
    def plan_caption_restore(
        self,
        experiment: Annotated[
            str,
            Field(
                pattern=r"^exp-[a-f0-9]{24}$",
                description="The experiment_id of a run that changed captions.",
            ),
        ],
        images: Annotated[list[ImageId], Field(min_length=1, max_length=500)]
        | None = None,
        force: bool = False,
        include_text: bool = False,
    ) -> dict:
        """Plan to undo a run of plan_caption_edit, store it for 15 minutes and return a plan_id. Nothing is written. Running it puts back every caption that the run wrote, byte for byte, or those of the chosen images, and removes the caption of a picture that had none. All other captions stay as they are. It is refused, and names the pictures, when a caption was edited again since that run (edited_since), when other pictures use a caption file now (pictures_changed), or when it is not known whether the run or somebody else wrote a caption, because the run was interrupted (uncertain). It is also refused when the folder cannot be proven to be the same one. With force=true the plan lists them, and running it replaces what is there. The captions as they are now are copied first, so a restore can be undone in the same way. Needs the grant captions. Show the person the plan and its warnings before running it."""
        record, body = self._caption_run(experiment)
        dataset, ext = body["dataset"], body["caption_ext"]
        folder = self._dataset_folder(dataset)
        self._refuse_users(folder)
        check_backup(self.store.root, experiment, body)
        found = look(folder, ext)
        doubt = folder_doubt(body["binding"]["folder"], found.binding["folder"])
        wanted, uncertain = written(record, body["changes"])
        if images is not None:
            if set(images) - {i for c in wanted for i in c["images"]}:
                raise Problem("That run did not write the caption of such a picture.")
            wanted = [c for c in wanted if set(c["images"]) & set(images)]
        there = [c for c in wanted if c["file"] in found.captions]
        check_editable([found.captions[c["file"]] for c in there], text=False)
        changes, doubts = self._put_back(found, experiment, there, uncertain)
        if not changes:
            raise Problem("There is nothing to restore: the captions are as before.")
        warnings = doubt + self._doubt_texts(doubts)
        if warnings and not force:
            raise Problem(
                f"{' '.join(warnings)} Choose other pictures with images, or plan again with"
                " force."
            )
        if gone := len(wanted) - len(there):
            warnings.append(
                f"{captions(gone)} stay as they are, because their pictures are no longer there."
            )
        about = {"restores": experiment, **doubts, "warnings": warnings}
        return self._caption_plan(
            found, "restore_captions", dataset, ext, changes, about, include_text
        )

    def _caption_run(self, experiment: str) -> tuple[dict, dict]:
        """The record of a finished caption run and the body of its plan."""
        record = self._recorded(experiment)
        operation = ((record or {}).get("plan") or {}).get("operation")
        if operation not in CAPTION_OPERATIONS:
            raise Problem("This handle is not of a run that changed captions.")
        if record["state"] in ("submitted", "running"):
            raise Problem("This run is still working. Wait for its end.")
        key = experiment.replace("exp-", "plan-", 1)
        plan = self.store.get("plan", key, optional=True)
        if plan is None:
            raise Problem(DAMAGED)
        return record, plan["body"]

    def _put_back(
        self, found: Look, experiment: str, wanted: list[dict], uncertain: set[str]
    ) -> tuple[list[dict], dict[str, list[str]]]:
        """What differs from the backup, and the pictures where a restore may lose something."""
        changes: list[dict] = []
        doubts = {"edited_since": [], "pictures_changed": [], "uncertain": []}
        using = found.images
        for change in wanted:
            file, before = change["file"], change["before"]
            now, ids = found.captions[file], using[file]
            if now.mark == before:
                continue
            if now.mark != change["after"]:
                doubts["edited_since"] += ids
            elif file in uncertain:
                doubts["uncertain"] += ids
            if set(ids) != set(change["images"]):
                doubts["pictures_changed"] += ids
            raw = before and earlier(self.store.root, experiment, file, before)
            changes.append(
                {"file": file, "images": ids, "before": now.mark, "after": before}
                | {"old": now.raw.decode("utf-8-sig", "replace")}
                | {"text": None if raw is None else raw.decode("utf-8-sig", "replace")}
            )
        return changes, doubts

    def _doubt_texts(self, doubts: dict[str, list[str]]) -> list[str]:
        found = []
        if ids := doubts["edited_since"]:
            found.append(
                f"Captions were edited again after that run: {some(ids)}. These edits will be"
                " lost from the dataset."
            )
        if ids := doubts["uncertain"]:
            found.append(
                "The run was interrupted, and it is not known whether it or somebody else wrote"
                f" the caption of {some(ids)}. The text that is there now will be lost from the"
                " dataset."
            )
        if ids := doubts["pictures_changed"]:
            found.append(
                f"Caption files are used by other pictures than at that run: {some(ids)}. They"
                " would lose the caption that they have now."
            )
        if found:
            found.append("Only the backup of the restore will keep what is replaced.")
        return found
