"""check_captions: what the caption files of a dataset say, in counts."""

import json
import os

import pytest
from aitk_fake import touch

from atk_mcp.caption_files import CAPTION_LIMIT, image_id
from atk_mcp.caption_text import common_terms
from atk_mcp.client import Problem


def check(lab, captions, **args):
    handle = lab.dataset("faces", captions)
    return lab.workbench.check_captions(handle, **args)


def test_every_picture_is_in_one_count(lab):
    handle = lab.dataset(
        "faces",
        {"good": "a red kite", "none": None, "empty": " \n", "big": "x", "bad": "x"},
    )
    folder = lab.datasets / "faces"
    (folder / "big.txt").write_bytes(b"a" * (CAPTION_LIMIT + 1))
    (folder / "bad.txt").write_bytes(b"caf\xe9")
    touch(folder, "linked.jpg", "folder.jpg")
    (lab.root / "secret.txt").write_text("elsewhere", "utf-8")
    (folder / "linked.txt").symlink_to(lab.root / "secret.txt")
    (folder / "folder.txt").mkdir()
    got = lab.workbench.check_captions(handle, include_text=True)
    counts = ("pictures", "with_text", "without_caption", "empty", "not_utf8")
    counts += ("too_large", "links", "unreadable")
    assert [got[c] for c in counts] == [7, 1, 1, 1, 1, 1, 1, 1]
    assert "elsewhere" not in json.dumps(got)
    assert any("not UTF-8" in note and "stops" in note for note in got["notes"])


def test_a_caption_at_the_size_limit_is_read(lab):
    got = check(lab, {"a": "a" * CAPTION_LIMIT})
    assert (got["with_text"], got["too_large"]) == (1, 0)


def test_a_pipe_in_the_place_of_a_caption_does_not_hang(lab):
    handle = lab.dataset("faces", {"a": None})
    os.mkfifo(lab.datasets / "faces" / "a.txt")
    assert lab.workbench.check_captions(handle)["unreadable"] == 1


def test_the_trigger_is_counted_as_the_trainer_reads_it(lab):
    captions = {
        "first": "zetxil in a garden",
        "later": "a photo of zetxil, smiling",
        "twice": "zetxil beside zetxil",
        "placeholder": "[trigger] on a hill",
        "inside": "zetxils in a row",
        "case": "Zetxil in a garden",
        "without": "a garden",
        "missing": None,
    }
    got = check(lab, captions, trigger="zetxil")
    assert got["trigger"] == {
        "with": 4,
        "without": 2,
        "only_inside_another_word": 1,
        "more_than_once": 1,
        "first": 3,
        "elsewhere": 1,
    }


def test_without_a_trigger_nobody_looks_for_it(lab):
    assert check(lab, {"a": "zetxil"})["trigger"] is None


def test_a_blank_trigger_is_refused(lab):
    with pytest.raises(Problem, match="trigger"):
        check(lab, {"a": "zetxil"}, trigger="  ")


def test_identical_captions_and_lengths(lab):
    captions = {"a": "a red kite", "b": "a  red kite\n", "c": "one", "d": "one"}
    captions |= {"e": "one two\nthree four five", "f": ""}
    got = check(lab, captions)
    assert got["identical"] == {"groups": 2, "pictures": 4}
    assert got["words"] == {"min": 1, "median": 3, "max": 5}
    assert got["several_lines"] == 1


def test_a_dataset_without_any_caption(lab):
    got = check(lab, {"a": None}, include_text=True)
    assert got["words"] is None and got["common_terms"] == []


def test_text_is_in_the_answer_only_when_asked_for(lab):
    captions = {"a": "zetxil wearing a crimson scarf", "b": "zetxil, crimson scarf"}
    got = check(lab, captions, trigger="zetxil")
    text = json.dumps(got)
    for private in ("crimson", "scarf", "zetxil", str(lab.root), "a.txt"):
        assert private not in text
    got = check(lab, captions, trigger="zetxil", include_text=True)
    assert got["captions"][0] == {
        "image": image_id("a.jpg"),
        "status": "text",
        "caption": captions["a"],
    }
    assert got["common_terms"][:3] == [
        {"term": "crimson", "captions": 2, "share": 1.0},
        {"term": "crimson scarf", "captions": 2, "share": 1.0},
        {"term": "scarf", "captions": 2, "share": 1.0},
    ]
    assert got["captions_left_out"] == 0


def test_every_picture_is_listed_with_its_status(lab):
    """set is for the pictures without a caption, so their ids have to be there."""
    handle = lab.dataset("faces", {"a": "a kite", "b": None, "c": "", "d": "x"})
    folder = lab.datasets / "faces"
    (folder / "d.txt").write_bytes(b"\xe9")
    got = lab.workbench.check_captions(handle, include_text=True)
    rows = {(r["status"], r["caption"]) for r in got["captions"]}
    assert rows == {
        *(("text", "a kite"), ("missing", None), ("empty", ""), ("not_utf8", None)),
    }
    missing = next(r["image"] for r in got["captions"] if r["status"] == "missing")
    plan = lab.workbench.plan_caption_edit(
        handle, "set", images=[missing], texts=["a boat"]
    )
    assert plan["changes"] == 1 and plan["images"][0]["before_sha256"] is None


def test_a_long_list_keeps_the_pictures_without_text(lab, monkeypatch):
    monkeypatch.setattr("atk_mcp.caption_check.SHOWN_CAPTIONS", 1)
    got = check(lab, {"a": "a kite", "b": None}, include_text=True)
    assert [r["status"] for r in got["captions"]] == ["missing"]
    assert got["captions_left_out"] == 1


def test_the_note_about_the_trigger_names_the_exceptions(lab):
    [note] = check(lab, {"a": None})["notes"]
    assert "regularisation" in note and "dropout" in note


def test_common_terms_leave_out_the_trigger_and_small_words():
    texts = ["Zet xil with the red hair, blue eyes", "zet xil has RED hair. Blue sky"]
    found = {t["term"]: t["captions"] for t in common_terms(texts, "zet xil")}
    # Two words belong together only inside one part of a sentence.
    assert found == {"red": 2, "hair": 2, "red hair": 2, "blue": 2}


def test_a_term_counts_once_per_caption_and_twenty_are_shown():
    words = " ".join(f"w{n}" for n in range(30))
    found = common_terms([f"{words} w1 w1", words, "w1"], None)
    assert len(found) == 20
    assert found[0] == {"term": "w1", "captions": 3, "share": 1.0}


def test_subfolders_and_shared_captions(lab):
    handle = lab.dataset("faces", {"a": "one", "sub.x": "two"})
    folder = lab.datasets / "faces"
    touch(folder, "a.png")  # the trainer reads a.txt for both
    touch(folder / "sub", "a.jpg")
    (folder / "sub" / "a.txt").write_text("three", "utf-8")
    got = lab.workbench.check_captions(handle, include_text=True)
    assert (got["pictures"], got["shared_caption"]) == (4, 2)
    ids = {c["image"]: c["caption"] for c in got["captions"]}
    assert ids[image_id("sub/a.jpg")] == "three" and ids[image_id("sub.x.jpg")] == "two"


def test_another_caption_extension(lab):
    handle = lab.dataset("faces", {"a": None})
    (lab.datasets / "faces" / "a.caption").write_text("a kite", "utf-8")
    got = lab.workbench.check_captions(handle, caption_ext=".caption")
    assert (got["with_text"], got["caption_ext"]) == (1, "caption")


@pytest.mark.parametrize("bad", ["jpg", ".PNG", "mp4", "safetensors", "npz"])
def test_a_picture_is_never_taken_for_a_caption(lab, bad):
    with pytest.raises(Problem, match="caption_ext"):
        check(lab, {"a": "x"}, caption_ext=bad)


def test_a_linked_dataset_is_refused(lab):
    handle = lab.dataset("faces", {"a": "x"})
    (lab.datasets / "faces").rename(lab.root / "elsewhere")
    (lab.datasets / "faces").symlink_to(lab.root / "elsewhere")
    with pytest.raises(Problem, match="link"):
        lab.workbench.check_captions(handle)


def test_checking_changes_nothing(lab):
    handle = lab.dataset("faces", {"a": "x", "b": None})
    folder = lab.datasets / "faces"
    before = {p.name: p.stat().st_mtime_ns for p in folder.iterdir()}
    lab.workbench.check_captions(handle)
    assert {p.name: p.stat().st_mtime_ns for p in folder.iterdir()} == before
    assert lab.fake.acts == []
