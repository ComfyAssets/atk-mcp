"""plan_caption_edit, and how run_experiment writes the captions of an edit or a restore."""

import os
import re
import unicodedata
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

from .caption_backup import check_place, earlier, make_backup, size
from .caption_check import clean_trigger
from .caption_files import (
    CAPTION_LIMIT,
    Caption,
    CaptionExtension,
    ImageId,
    Look,
    extension,
    look,
    read,
    sha,
    write,
)
from .caption_text import added, removed_term, replaced, trigger_pattern
from .caption_users import triggers, users
from .client import Problem, Uncertain
from .datasets import DatasetHandle
from .run_record import Partly, Run

SHOWN_CHANGES = 200
Phrase = Annotated[str, Field(min_length=1, max_length=300)]
CaptionText = Annotated[str, Field(max_length=8000)]
# The inputs that each operation needs. images and trigger go with all of them.
NEEDS = {
    "replace": {"find", "replace_with"},
    "add": {"text", "position"},
    "remove_term": {"term"},
    "set": {"images", "texts"},
}
CHANGED = (
    "The captions or pictures changed after the plan. Look again and make a new plan."
)
WAIT = "Captions can be changed when it has ended."
CACHES = (
    "AI Toolkit's caches in the dataset folder are not touched. The cache of text embeddings is"
    " named by the caption's text, so the next training makes a new entry for a changed caption"
    " and the old one stays unused. The cache of pictures does not depend on captions."
)
ONE_FILE = "Pictures with the same name and another extension share one caption file."
NO_TRIGGER = (
    "No trigger was given and no job names one for this dataset, so an edit that removes it"
    " would go unnoticed."
)
BOXES = (
    "{} have a boxes file, which counts the words of its caption. The boxes may not fit the"
    " changed caption."
)


def captions(count: int) -> str:
    return f"{count} caption{'' if count == 1 else 's'}"


def check_text(name: str, text: str, lines: bool = False) -> None:
    kinds = {unicodedata.category(c) for c in text if not (lines and c == "\n")}
    if kinds & {"Cc", "Cs"}:
        raise Problem(f"{name} has a character that a caption cannot hold.")


def check_inputs(operation: str, given: dict) -> None:
    """Exactly the inputs of the operation, and nothing that would be ignored."""
    needed, there = NEEDS[operation], {k for k, v in given.items() if v is not None}
    if there - {"images"} != needed - {"images"} or needed - there:
        names = ", ".join(sorted(needed))
        raise Problem(f"The operation {operation} needs exactly: {names}.")
    for name in ("find", "replace_with", "text", "term"):
        if name in there:
            check_text(name, given[name])
            if not given[name].strip(" ,") and name in ("text", "term"):
                raise Problem(f"{name} is empty.")
    images, texts = given["images"] or [], given["texts"] or []
    if len(set(images)) != len(images):
        raise Problem("Name each picture once.")
    if operation == "set" and len(images) != len(texts):
        raise Problem("Give one text for each picture.")
    for text in texts:
        check_text("texts", text, lines=True)


def chosen(found: Look, images: list[str] | None) -> dict[str, list[str]]:
    """The caption files to edit, each with the ids of its pictures."""
    by_file = found.images
    if images is None:
        return by_file
    if set(images) - {i for ids in by_file.values() for i in ids}:
        raise Problem(
            "A picture is not in this dataset. Use the ids of check_captions."
        )
    return {file: ids for file, ids in by_file.items() if set(ids) & set(images)}


def check_editable(files: list[Caption], text: bool = True) -> None:
    """Refuse a caption that would be written through a link, or whose text is not known."""
    bad = [
        c
        for c in files
        if c.kind not in ("ok", "missing") or text and c.kind == "ok" and c.text is None
    ]
    if bad:
        raise Problem(
            f"{captions(len(bad))} cannot be changed: a link, not a plain file, over 64 KiB or"
            " not UTF-8. check_captions counts them. Fix them first, or choose other pictures"
            " with images."
        )


def new_text(operation: str, old: str, given: dict, trigger: str | None) -> str:
    """The edited caption. Its last line break is kept, and none is added."""
    end = re.search(r"(?:\r?\n)?\Z", old)
    text = old[: end.start()]
    if operation == "replace":
        text = replaced(text, given["find"], given["replace_with"])
    elif operation == "add":
        text = added(text, given["text"].strip(" ,"), given["position"], trigger)
    else:
        text = removed_term(text, given["term"].strip(" ,"))
    return text + end.group()


def loses_trigger(before: str, after: str, known: set[str]) -> bool:
    patterns = [trigger_pattern(name) for name in known] or [trigger_pattern(None)]
    return any(p.search(before) and not p.search(after) for p in patterns)


def outcome(body: dict, now: Look) -> tuple[list[str], list[str], int]:
    """The pictures whose caption is as planned, the others, and how many more changed."""
    marks, planned = now.binding["captions"], {c["file"] for c in body["changes"]}
    done, remaining = [], []
    for change in body["changes"]:
        file = change["file"]
        # A caption whose picture is gone is not in the scan and can still be there.
        mark = marks[file] if file in marks else read(now.folder, file).mark
        same = mark == change["after"]
        (done if same else remaining).extend(change["images"])
    old = body["binding"]["captions"]
    others = sum(
        marks.get(file) != old.get(file) for file in (old.keys() | marks) - planned
    )
    return done, remaining, others


class CaptionEdit:
    def plan_caption_edit(
        self,
        dataset: DatasetHandle,
        operation: Literal["replace", "add", "remove_term", "set"],
        find: Phrase | None = None,
        replace_with: Phrase | None = None,
        text: Phrase | None = None,
        position: Literal["start", "after_trigger", "end"] | None = None,
        term: Phrase | None = None,
        images: Annotated[list[ImageId], Field(min_length=1, max_length=500)]
        | None = None,
        texts: Annotated[list[CaptionText], Field(min_length=1, max_length=20)]
        | None = None,
        trigger: str | None = None,
        allow_trigger_removal: bool = False,
        include_text: bool = False,
        caption_ext: CaptionExtension = "txt",
    ) -> dict:
        """Plan a change of a dataset's captions, store it for 15 minutes and return a plan_id. Nothing is written. replace puts replace_with in the place of find (whole words, case as given). add puts text at position start, after_trigger (needs trigger) or end, unless the caption has it already. remove_term takes a word or phrase out, with the comma or space it would leave. set gives up to 20 images new full texts, also to a picture without a caption. images limits the other operations to some pictures; their ids come from check_captions with include_text=true. An edit that removes the trigger from a caption is refused unless allow_trigger_removal is true; give the trigger so that this is noticed. The answer has the number of captions that change, and the ids with hashes before and after; include_text=true adds both texts. Refused while a job that is queued, running or stopping uses the dataset. Running the plan needs the grant captions. It copies all captions of the dataset first, and plan_caption_restore undoes the edit. Show the person the plan and its warnings, best with the texts, before running it."""
        given = {
            **{"find": find, "replace_with": replace_with, "text": text},
            **{"position": position, "term": term, "images": images, "texts": texts},
        }
        check_inputs(operation, given)
        ext, trigger = extension(caption_ext), clean_trigger(trigger)
        if position == "after_trigger" and trigger is None:
            raise Problem("Give the trigger, so that its place can be found.")
        folder = self._dataset_folder(dataset)
        rows = self._refuse_users(folder)
        found = look(folder, ext)
        files = chosen(found, images)
        check_editable([found.captions[file] for file in files])
        if operation == "set":
            changes = self._set(found, files, images, texts)
        else:
            changes = self._edited(found, files, operation, given, trigger)
        if not changes:
            raise Problem("This edit would change nothing.")
        known = triggers(folder, rows) | ({trigger} if trigger else set())
        removed = sum(loses_trigger(c["old"], c["text"], known) for c in changes)
        if removed and not allow_trigger_removal:
            raise Problem(
                f"This edit removes the trigger from {captions(removed)}. It can be the trigger"
                " you gave, [trigger], or that of a job with this dataset. If that is meant,"
                " plan again with allow_trigger_removal."
            )
        missing = sum(found.captions[file].kind == "missing" for file in files)
        about = {
            "edit": operation,
            "not_changed": len(files) - len(changes) - (operation != "set") * missing,
            "without_caption": missing,
            "trigger_removed": removed,
            "warnings": self._edit_warnings(found, changes, known),
        }
        return self._caption_plan(
            found, "edit_captions", dataset, ext, changes, about, include_text
        )

    def _set(
        self, found: Look, files: dict, images: list[str], texts: list[str]
    ) -> list[dict]:
        if len(files) != len(images):
            raise Problem(f"Two of these pictures share a caption. {ONE_FILE}")
        by_image, changes = dict(zip(images, texts, strict=True)), []
        for file, ids in files.items():
            old = found.captions[file].text
            end = re.search(r"(?:\r?\n)?\Z", old or "").group()
            text = next(by_image[i] for i in ids if i in by_image).rstrip("\n") + end
            if text != old:
                changes.append(self._change(found, file, ids, text))
        return changes

    def _edited(
        self, found: Look, files: dict, operation: str, given: dict, trigger: str | None
    ) -> list[dict]:
        changes = []
        for file, ids in files.items():
            old = found.captions[file].text
            if old is None:
                continue  # no caption: only set makes one
            text = new_text(operation, old, given, trigger)
            if text != old:
                changes.append(self._change(found, file, ids, text))
        return changes

    def _change(self, found: Look, file: str, ids: list[str], text: str) -> dict:
        raw = text.encode()
        if len(raw) > CAPTION_LIMIT:
            raise Problem("A caption would be larger than 64 KiB.")
        old = found.captions[file]
        return {
            **{"file": file, "images": ids, "before": old.mark, "after": sha(raw)},
            **{"text": text, "old": old.text or ""},
        }

    def _edit_warnings(self, found: Look, changes: list, known: set[str]) -> list[str]:
        warnings = [] if known else [NO_TRIGGER]
        if empty := sum(not c["text"].strip() for c in changes):
            warnings.append(f"{captions(empty)} would be empty.")
        boxes = 0
        for change in changes:
            stem, ext = os.path.splitext(found.folder / change["file"])
            boxes += os.path.lexists(f"{stem}.boxes{ext}")
        return warnings + ([BOXES.format(captions(boxes))] if boxes else [])

    def _caption_plan(
        self,
        found: Look,
        operation: str,
        dataset: str,
        ext: str,
        changes: list[dict],
        about: dict,
        include_text: bool,
    ) -> dict:
        check_place(self.store.root)
        names = {c["file"].casefold() for c in changes}
        if len(names) != len(changes):
            raise Problem(
                "Two caption files differ only in upper and lower case. Rename one first."
            )
        edits = operation == "edit_captions"
        keep = ("file", "images", "before", "after", *(("text",) if edits else ()))
        body = {
            **{"operation": operation, "dataset": dataset, "caption_ext": ext},
            **{k: about[k] for k in ("edit", "restores") if k in about},
            "changes": [{k: c[k] for k in keep} for c in changes],
            "binding": found.binding,
        }
        rows = [self._row_of(c, include_text) for c in changes[:SHOWN_CHANGES]]
        return {
            **{"operation": operation, "dataset": dataset, "changes": len(changes)},
            **about,
            "images": rows,
            "images_left_out": len(changes) - len(rows),
            "backup": size(found),
            "notes": [CACHES],
            "note": "Nothing was written. Running the plan copies all captions first.",
            **self.preview(body),
        }

    def _row_of(self, change: dict, include_text: bool) -> dict:
        first, *others = change["images"]
        row = {
            "image": first,
            "before_sha256": change["before"] and change["before"][:12],
            "after_sha256": change["after"] and change["after"][:12],
        }
        if others:
            row["shared_with"] = others
        if include_text:
            old = None if change["before"] is None else change["old"]
            row |= {"before": old, "after": change["text"]}
        return row

    def _refuse_users(self, folder: Path) -> list[dict]:
        rows = self.client.jobs()
        if reasons := users(folder, rows, self.job_handle):
            raise Problem(f"{' '.join(reasons)} {WAIT}")
        return rows

    # The run

    def _look_at_captions(self, body: dict) -> list[str]:
        """The reasons to wait. A Problem when anything in the folder changed since the plan."""
        self._planned_look(body)
        folder = self._dataset_folder(body["dataset"])
        return users(folder, self.client.jobs(), self.job_handle)

    def _planned_look(self, body: dict) -> Look:
        found = look(self._dataset_folder(body["dataset"]), body["caption_ext"])
        if found.binding != body["binding"]:
            raise Problem(CHANGED)
        return found

    def _do_captions(self, run: Run, body: dict) -> str:
        found = self._planned_look(body)
        backup = make_backup(self.store.root, run.key, found, body)
        contents = [self._content(body, change) for change in body["changes"]]
        # The backup took time, so look again right before the first write.
        found = self._planned_look(body)
        self._refuse_users(found.folder)
        run.record["result"]["backup"] = backup
        run.send("write_captions", lambda: self._write_captions(run, body, contents))
        return (
            "Every planned caption was written and checked, and no other caption changed."
            " plan_caption_restore undoes it."
        )

    def _content(self, body: dict, change: dict) -> bytes | None:
        """The planned bytes of one caption; None removes it."""
        if change["after"] is None:
            return None
        if body["operation"] == "restore_captions":
            name, wanted = change["file"], change["after"]
            return earlier(self.store.root, body["restores"], name, wanted)
        return change["text"].encode()

    def _write_captions(self, run: Run, body: dict, contents: list) -> None:
        """Write one after the other, stop at the first problem, and then read all again."""
        result = run.record["result"]
        stopped = self._write_each(run, body, contents)
        unsure = isinstance(stopped, Uncertain)
        try:
            now = look(self._dataset_folder(body["dataset"]), body["caption_ext"])
        except Problem as exc:
            raise Uncertain(f"The captions could not be read again. {exc}") from None
        done, remaining, others = outcome(body, now)
        result |= {"changed": len(done), "others_changed": others}
        if unsure:
            raise stopped
        if not remaining and not others:
            return
        result |= {"done": done, "remaining": remaining}
        detail = stopped or "Somebody else changed captions during the run."
        if not result["written"]:
            raise Problem(f"{detail} This run wrote no caption.")
        raise Partly(
            f"{detail} done and remaining name the pictures. Nothing is tried again;"
            " plan_caption_restore undoes what was written."
        )

    def _write_each(self, run: Run, body: dict, contents: list) -> Problem | None:
        """Write in the order of the plan. Gives the problem that stopped it.

        written and uncertain count captions in that order. They are stored before each write,
        so that a restore after a crash knows which files this run touched.
        """
        result, planned = run.record["result"], body["binding"]["folder"]
        result |= {"written": 0, "uncertain": 0}
        try:
            folder = self._dataset_folder(body["dataset"])
            for count, (change, raw) in enumerate(
                zip(body["changes"], contents, strict=True)
            ):
                result |= {"written": count, "uncertain": 1}
                run.save()
                write(folder, planned, change["file"], change["before"], raw)
        except Uncertain as exc:
            return exc
        except Problem as exc:
            result["uncertain"] = 0
            return exc
        result |= {"written": len(contents), "uncertain": 0}
        return None

    def _captions_now(self, key: str) -> dict:
        """For a run whose end is not known: which captions are as planned at this moment."""
        done = remaining = None
        try:
            body = self.store.get("plan", key.replace("exp-", "plan-", 1))["body"]
            folder = self._dataset_folder(body["dataset"])
            done, remaining, _ = outcome(body, look(folder, body["caption_ext"]))
        except Problem:
            pass  # the record stays readable without AI Toolkit or the folder
        return {"as_planned": done, "not_as_planned": remaining}
