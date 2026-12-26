"""check_captions: what the captions of a dataset say, in counts. It reads files only."""

import statistics
from collections import Counter

from .caption_files import CaptionExtension, Look, extension, image_id, look
from .caption_text import common_terms, trigger_counts
from .client import Problem
from .datasets import DatasetHandle

SHOWN_CAPTIONS = 500
KINDS = ("without_caption", "empty", "not_utf8", "too_large", "links", "unreadable")
# The status of one picture, where its count has a name for many.
STATUS = {"with_text": "text", "without_caption": "missing", "links": "link"}
NOT_UTF8 = (
    "The trainer reads captions as UTF-8. One that is not UTF-8 stops the training with an"
    " error."
)
NO_TEXT = (
    "The trainer uses the dataset's default caption for a picture without text, if the job has"
    " one, and otherwise no text. If the job has a trigger, it is put in front,"
    " but not in a regularisation dataset. Caption dropout can leave out any caption at some steps."
)
LINKS = "Links were not read here, but the trainer does follow a linked caption file."
INSIDE = (
    "The trainer finds the trigger also inside a longer word, and then it does not add the"
    " trigger."
)


def kind_of(look: Look, picture: str) -> str:
    """In which count a picture belongs."""
    caption = look.captions[look.pictures[picture]]
    if caption.kind != "ok":
        return "without_caption" if caption.kind == "missing" else caption.kind
    if caption.text is None:
        return "not_utf8"
    return "with_text" if caption.text.strip() else "empty"


def clean_trigger(trigger: str | None) -> str | None:
    if trigger is not None and not trigger.strip():
        raise Problem("The trigger is empty. Leave it out instead.")
    return trigger and trigger.strip()


class CaptionCheck:
    def check_captions(
        self,
        dataset: DatasetHandle,
        trigger: str | None = None,
        include_text: bool = False,
        caption_ext: CaptionExtension = "txt",
    ) -> dict:
        """Count what the caption files of a dataset say, as AI Toolkit's trainer would read them. Every picture is in one of: with_text, without_caption, empty, not_utf8, too_large (over 64 KiB), links or unreadable. With trigger: how many captions have it as a whole word (case as given; [trigger] counts too), have it first, more than once, only inside another word, or not at all. identical counts captions with the same text, words is their length. include_text=true adds every picture with its img- id, which plan_caption_edit takes, its status and its caption (null when there is none to read), and common_terms: the words and two-word phrases in the most captions. A trait that is named in nearly every caption tends to be tied to those words, and one that is never named to the trigger. Captions are private, so ask for the text only when the person wants it. Changes nothing."""
        ext, trigger = extension(caption_ext), clean_trigger(trigger)
        found = look(self._dataset_folder(dataset), ext)
        kinds = {picture: kind_of(found, picture) for picture in found.pictures}
        texts = {
            picture: found.captions[found.pictures[picture]].text
            for picture, kind in kinds.items()
            if kind == "with_text"
        }
        counts, values = Counter(kinds.values()), list(texts.values())
        same = Counter(" ".join(text.split()) for text in values)
        groups = [count for count in same.values() if count > 1]
        lengths = [len(text.split()) for text in values]
        inside = trigger_counts(values, trigger) if trigger else None
        result = {
            "dataset": dataset,
            "caption_ext": ext[1:],
            "pictures": len(kinds),
            "with_text": counts["with_text"],
            **{kind: counts[kind] for kind in KINDS},
            "shared_caption": sum(
                len(ids) for ids in found.images.values() if len(ids) > 1
            ),
            "linked_folders": found.linked_folders,
            "trigger": inside,
            "identical": {"groups": len(groups), "pictures": sum(groups)},
            "words": {
                "min": min(lengths),
                "median": statistics.median(lengths),
                "max": max(lengths),
            }
            if lengths
            else None,
            "several_lines": sum(len(t.strip().splitlines()) > 1 for t in values),
            "notes": self._caption_notes(counts, inside),
        }
        if include_text:
            # Those without text first: they are what set is for, and few.
            order = sorted(kinds, key=lambda picture: kinds[picture] == "with_text")
            shown = order[:SHOWN_CAPTIONS]
            result["common_terms"] = common_terms(values, trigger)
            result["captions"] = [
                {
                    "image": image_id(picture),
                    "status": STATUS.get(kinds[picture], kinds[picture]),
                    "caption": found.captions[found.pictures[picture]].text,
                }
                for picture in shown
            ]
            result["captions_left_out"] = len(order) - len(shown)
        return result

    def _caption_notes(self, counts: Counter, trigger: dict | None) -> list[str]:
        notes = [NOT_UTF8] if counts["not_utf8"] else []
        notes += [NO_TEXT] if counts["without_caption"] + counts["empty"] else []
        notes += [LINKS] if counts["links"] else []
        if trigger and trigger["only_inside_another_word"]:
            notes.append(INSIDE)
        return notes
