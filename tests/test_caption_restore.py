"""plan_caption_restore: every byte back, and nothing lost by accident."""

import json
import shutil

import pytest
from aitk_fake import touch
from conftest import CAPTIONS

from atk_mcp import caption_edit
from atk_mcp.caption_files import image_id
from atk_mcp.client import Problem

SET = {
    "operation": "set",
    "images": [image_id(f"{n}.jpg") for n in "abd"],
    "texts": ["one", "two", "three"],
}


@pytest.fixture
def edited(faces):
    """The files before an edit of three pictures, one without a caption, and the edit."""
    (faces.folder / "a.txt").write_bytes(b"\xef\xbb\xbfzetxil \xc3\xa9 \r\n")
    before = faces.files()
    done = faces.run(**SET)
    assert done["state"] == "complete"
    return before, done["experiment_id"]


def backups(lab):
    return lab.workbench.store.root / "backups"


def plan(lab, experiment, **args):
    return lab.workbench.plan_caption_restore(experiment, **args)


def test_a_restore_brings_back_every_byte(lab, faces, edited):
    before, experiment = edited
    got = plan(lab, experiment)
    assert (got["operation"], got["changes"]) == ("restore_captions", 3)
    assert [r["after_sha256"] is None for r in got["images"]] == [False, False, True]
    assert (got["needs_grant"], got["restores"]) == ("captions", experiment)
    assert "zetxil" not in json.dumps(got) and "three" not in json.dumps(got)
    assert lab.run(got["plan_id"])["state"] == "complete"
    assert faces.files() == before  # and d.txt is gone again


def test_the_text_of_a_restore_comes_when_asked(lab, edited):
    rows = plan(lab, edited[1], include_text=True)["images"]
    assert (rows[1]["before"], rows[1]["after"]) == ("two\n", CAPTIONS["b"])
    assert (rows[2]["before"], rows[2]["after"]) == ("three", None)


def test_a_restore_of_chosen_pictures(lab, faces, edited):
    got = plan(lab, edited[1], images=[image_id("b.jpg")])
    assert lab.run(got["plan_id"])["state"] == "complete"
    assert (faces.text("a"), faces.text("b")) == ("one\r\n", CAPTIONS["b"])
    with pytest.raises(Problem, match="picture"):
        plan(lab, edited[1], images=[image_id("c.jpg")])


def test_a_later_edit_is_not_lost_by_accident(lab, faces, edited):
    before, experiment = edited
    (faces.folder / "b.txt").write_text("my own words", "utf-8")
    with pytest.raises(Problem, match="force") as refused:
        plan(lab, experiment)
    assert image_id("b.jpg") in str(refused.value)
    assert "own words" not in str(refused.value)
    got = plan(lab, experiment, force=True)
    assert got["edited_since"] == [image_id("b.jpg")]
    assert any("lost" in w for w in got["warnings"])
    done = lab.run(got["plan_id"])
    assert done["state"] == "complete" and faces.files() == before
    # What was lost is in the backup of the restore.
    back = plan(lab, done["experiment_id"])
    assert lab.run(back["plan_id"])["state"] == "complete"
    assert faces.text("b") == "my own words" and faces.text("d") == "three"


def test_captions_that_the_edit_did_not_touch_stay(lab, faces, edited):
    (faces.folder / "c.txt").write_text("newer", "utf-8")
    assert lab.run(plan(lab, edited[1])["plan_id"])["state"] == "complete"
    assert faces.text("c") == "newer"


def test_a_change_after_the_restore_plan_voids_it(lab, faces, edited):
    got = plan(lab, edited[1])
    (faces.folder / "b.txt").write_text("newer", "utf-8")
    with pytest.raises(Problem, match="changed after the plan"):
        lab.run(got["plan_id"])
    assert faces.text("b") == "newer" and faces.text("a") == "one\r\n"


def partial_run(faces, monkeypatch, stop):
    """An edit that writes a.txt; at b.txt, stop decides what happens. d.txt never comes."""
    write = caption_edit.write

    def watched(*args):
        if args[2] == "b.txt":
            stop(lambda: write(*args))
        else:
            write(*args)

    with monkeypatch.context() as patch:
        patch.setattr(caption_edit, "write", watched)
        return faces.run(**SET)


def refuse(write):
    raise Problem("stopped")


def test_only_what_was_written_is_undone(lab, faces, monkeypatch):
    done = partial_run(faces, monkeypatch, refuse)
    assert done["state"] == "partial"
    assert (done["result"]["written"], done["result"]["uncertain"]) == (1, 0)
    # Somebody else then writes the very texts that the run had planned.
    (faces.folder / "b.txt").write_text("two\n", "utf-8")
    (faces.folder / "d.txt").write_text("three", "utf-8")
    got = plan(lab, done["experiment_id"])
    assert [r["image"] for r in got["images"]] == [image_id("a.jpg")]
    assert lab.run(got["plan_id"])["state"] == "complete"
    assert faces.text("a") == CAPTIONS["a"]
    assert (faces.text("b"), faces.text("d")) == ("two\n", "three")


def test_a_run_that_wrote_nothing_cannot_be_restored(lab, faces, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(caption_edit, "write", lambda *args: refuse(None))
        done = faces.run(**SET)
    assert done["state"] == "failed"
    (faces.folder / "a.txt").write_text("one", "utf-8")
    with pytest.raises(Problem, match="wrote no caption"):
        plan(lab, done["experiment_id"], force=True)


@pytest.mark.parametrize("arrived", [True, False])
def test_an_uncertain_write_needs_force(lab, faces, monkeypatch, arrived):
    def cut_off(write):
        if arrived:
            write()
        raise RuntimeError("as after a crash")

    done = partial_run(faces, monkeypatch, cut_off)
    assert done["state"] == "unknown"
    assert (done["result"]["written"], done["result"]["uncertain"]) == (1, 1)
    if not arrived:
        assert plan(lab, done["experiment_id"])["changes"] == 1
        return
    with pytest.raises(Problem, match="not known.*force") as refused:
        plan(lab, done["experiment_id"])
    assert image_id("b.jpg") in str(refused.value)
    got = plan(lab, done["experiment_id"], force=True)
    assert got["uncertain"] == [image_id("b.jpg")] and got["changes"] == 2
    assert any("lost" in w for w in got["warnings"])
    assert lab.run(got["plan_id"])["state"] == "complete"
    assert faces.text("b") == CAPTIONS["b"]


def test_another_folder_with_the_same_name_is_not_restored(lab, faces, edited):
    copy = lab.root / "copy"
    shutil.copytree(faces.folder, copy)
    faces.folder.rename(lab.root / "moved")
    copy.rename(faces.folder)
    with pytest.raises(Problem, match="another folder"):
        plan(lab, edited[1], force=True)


def test_the_same_inode_on_another_device_needs_force(lab, faces, edited):
    """The same folder after a restart, or a copy on another disk: nobody can tell."""
    before, experiment = edited
    key = experiment.replace("exp-", "plan-")
    stored = lab.workbench.store.get("plan", key)
    stored["body"]["binding"]["folder"][0] += 1
    lab.workbench.store.put(key, stored)
    with pytest.raises(Problem, match="restart.*copy on another disk.*force"):
        plan(lab, experiment)
    got = plan(lab, experiment, force=True)
    assert any("could not be proven" in w for w in got["warnings"])
    assert lab.run(got["plan_id"])["state"] == "complete"
    assert faces.files() == before


def test_a_certain_folder_is_not_doubted(lab, edited):
    assert plan(lab, edited[1])["warnings"] == []


@pytest.mark.parametrize("replaced", [True, False])
def test_a_caption_that_other_pictures_use_now(lab, faces, edited, replaced):
    """d.txt was made for d.jpg. Its removal would take it from d.png too."""
    touch(faces.folder, "d.png")
    if replaced:
        (faces.folder / "d.jpg").unlink()
    with pytest.raises(Problem, match="other pictures.*force") as refused:
        plan(lab, edited[1])
    assert image_id("d.png") in str(refused.value)
    assert plan(lab, edited[1], images=[image_id("a.jpg")])["changes"] == 1
    got = plan(lab, edited[1], force=True)
    now = {image_id("d.png")} | (set() if replaced else {image_id("d.jpg")})
    row = got["images"][2]
    assert {row["image"], *row.get("shared_with", [])} == now
    assert set(got["pictures_changed"]) == now


def test_a_caption_that_stays_without_its_picture_is_not_called_removed(
    lab, faces, edited, monkeypatch
):
    write = caption_edit.write

    def watched(*args):
        if args[2] == "d.txt":
            (faces.folder / "d.jpg").unlink()
            raise Problem("stopped")
        write(*args)

    got = plan(lab, edited[1])
    monkeypatch.setattr(caption_edit, "write", watched)
    done = lab.run(got["plan_id"])
    assert done["state"] == "partial"
    assert done["result"]["remaining"] == [image_id("d.jpg")]
    assert faces.text("d") == "three"


@pytest.mark.parametrize(
    "damage",
    [
        lambda m: m["changes"][1].update(before=None),
        lambda m: m["changes"].pop(),
        lambda m: m["changes"][0].update(images=[]),
        lambda m: m.update(dataset="ds-" + "0" * 24),
        lambda m: m.update(caption_ext=".caption"),
        lambda m: m["files"].pop("b.txt"),
        lambda m: m.update(changes=None),
    ],
)
def test_a_manifest_that_differs_from_the_plan_is_refused(lab, faces, edited, damage):
    path = backups(lab) / edited[1] / "manifest.json"
    manifest = json.loads(path.read_text("utf-8"))
    damage(manifest)
    path.write_text(json.dumps(manifest), "utf-8")
    with pytest.raises(Problem, match="backup"):
        plan(lab, edited[1], force=True)


def test_a_copy_of_a_caption_that_did_not_exist_is_refused(lab, edited):
    path = backups(lab) / edited[1] / "files" / "d.txt"
    path.write_text("an old caption", "utf-8")
    with pytest.raises(Problem, match="backup"):
        plan(lab, edited[1])


def test_nothing_is_left_to_restore(lab, edited):
    lab.run(plan(lab, edited[1])["plan_id"])
    with pytest.raises(Problem, match="nothing to restore"):
        plan(lab, edited[1])


def test_a_picture_that_is_gone_is_left_out(lab, faces, edited):
    (faces.folder / "b.jpg").unlink()
    got = plan(lab, edited[1])
    assert got["changes"] == 2 and any("no longer" in w for w in got["warnings"])


@pytest.mark.parametrize("damage", ["changed", "missing", "manifest", "link"])
def test_a_damaged_backup_is_refused(lab, faces, edited, damage):
    good, before = plan(lab, edited[1])["plan_id"], faces.files()
    place = backups(lab) / edited[1]
    copy = place / "files" / "b.txt"
    if damage == "changed":
        copy.write_text("other", "utf-8")
    elif damage == "missing":
        copy.unlink()
    elif damage == "manifest":
        (place / "manifest.json").write_text("{", "utf-8")
        with pytest.raises(Problem, match="backup"):
            plan(lab, edited[1])
        return
    else:
        place.rename(lab.root / "moved")
        place.symlink_to(lab.root / "moved")
    with pytest.raises(Problem, match="backup"):
        plan(lab, edited[1])
    assert lab.run(good)["state"] == "failed"
    assert faces.files() == before


def test_a_link_in_the_place_of_a_caption_is_refused(lab, faces, edited):
    outside = lab.root / "outside.txt"
    outside.write_text("two\n", "utf-8")
    (faces.folder / "b.txt").unlink()
    (faces.folder / "b.txt").symlink_to(outside)
    with pytest.raises(Problem, match="1 caption"):
        plan(lab, edited[1], force=True)
    assert outside.read_text("utf-8") == "two\n"


def test_a_job_on_the_folder_blocks_a_restore(lab, faces, edited):
    got = plan(lab, edited[1])
    faces.use("queued")
    with pytest.raises(Problem, match="uses this dataset"):
        plan(lab, edited[1])
    assert lab.run(got["plan_id"])["state"] == "busy"


def test_only_a_run_that_changed_captions_can_be_restored(lab, grant):
    grant("train_start")
    done = lab.run(lab.plan_action("start"))
    with pytest.raises(Problem, match="captions"):
        plan(lab, done["experiment_id"])
    with pytest.raises(Problem, match="handle"):
        plan(lab, f"exp-{1:024x}")


def test_a_running_edit_cannot_be_restored(lab, edited):
    store = lab.workbench.store
    record = store.get("exp", edited[1])
    store.put(edited[1], record | {"state": "running"})
    with store.lock(), pytest.raises(Problem, match="still"):
        plan(lab, edited[1])
