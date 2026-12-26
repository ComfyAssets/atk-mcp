"""plan_caption_edit and its run: a plan, a backup, one careful write."""

import json
import os
import stat
import threading

import pytest
from aitk_fake import touch
from conftest import CAPTIONS

from atk_mcp import caption_edit, caption_files
from atk_mcp.caption_files import CAPTION_LIMIT, image_id, sha
from atk_mcp.client import Problem


def backups(lab):
    return lab.workbench.store.root / "backups"


# -- the plan


def test_a_plan_shows_ids_and_hashes_and_no_text(faces):
    got = faces.plan()
    assert (got["operation"], got["edit"], got["changes"]) == (
        *("edit_captions", "replace"),
        2,
    )
    assert got["images"][0] == {
        "image": image_id("a.jpg"),
        "before_sha256": sha(b"zetxil in a red hat")[:12],
        "after_sha256": sha(b"zetxil in a blue hat")[:12],
    }
    assert (got["not_changed"], got["without_caption"]) == (1, 1)
    size = sum(len(t) for t in CAPTIONS.values() if t)
    assert got["backup"] == {"files": 3, "bytes": size}
    assert (got["needs_grant"], got["granted"]) == ("captions", True)
    assert any("cache" in note for note in got["notes"])
    text = json.dumps(got)
    for private in ("zetxil", "red hat", "blue", "a.txt", str(faces.lab.root)):
        assert private not in text


def test_a_plan_shows_the_text_when_asked(faces):
    [first, _] = faces.plan(include_text=True)["images"]
    assert (first["before"], first["after"]) == (
        "zetxil in a red hat",
        "zetxil in a blue hat",
    )


def test_planning_writes_nothing(faces):
    before = faces.files()
    faces.plan()
    assert faces.files() == before and not backups(faces.lab).exists()


@pytest.mark.parametrize(
    "args",
    [
        {"operation": "replace", "replace_with": None},
        {"operation": "replace", "text": "x"},
        {"operation": "add"},
        {"operation": "add", "text": "x"},
        {"operation": "add", "text": " , ", "position": "end"},
        {"operation": "add", "text": "x", "position": "after_trigger"},  # which one?
        {"operation": "remove_term"},
        {"operation": "set", "images": [image_id("a.jpg")]},
        {"operation": "set", "images": [image_id("a.jpg")], "texts": ["x", "y"]},
        {"operation": "set", "images": [image_id("a.jpg")] * 2, "texts": ["x", "y"]},
        {"operation": "set", "images": [image_id("zz.jpg")], "texts": ["x"]},
        {"operation": "set", "images": [image_id("a.jpg")], "texts": ["zetxil\x00"]},
        {"operation": "replace", "find": "red\nhat"},
        {"operation": "replace", "replace_with": "\ud800"},
        {"operation": "replace", "images": [image_id("zz.jpg")]},
        {"operation": "replace", "find": "absent"},  # would change nothing
        {"operation": "replace", "caption_ext": "jpg"},
    ],
)
def test_wrong_inputs_are_refused(faces, args):
    with pytest.raises(Problem):
        faces.plan(**args)


# -- each operation, run


def test_replace_across_the_folder(faces):
    done = faces.run()
    assert done["state"] == "complete"
    assert done["result"]["changed"] == 2
    assert faces.text("a") == "zetxil in a blue hat"
    assert faces.text("b") == "zetxil, blue hat, garden\n"
    assert faces.text("c") == CAPTIONS["c"]
    assert not (faces.folder / "d.txt").exists()
    assert faces.lab.fake.acts == []
    assert not [n for n in os.listdir(faces.folder) if n.startswith(".")]


def test_replace_in_chosen_pictures(faces):
    assert faces.run(images=[image_id("b.jpg")])["state"] == "complete"
    assert faces.text("a") == CAPTIONS["a"] and "blue" in faces.text("b")


def test_add_after_the_trigger(faces):
    done = faces.run(
        operation="add", text="smiling", position="after_trigger", trigger="zetxil"
    )
    assert done["state"] == "complete"
    assert faces.text("a") == "zetxil, smiling, in a red hat"
    assert faces.text("b") == "zetxil, smiling, red hat, garden\n"
    assert not (faces.folder / "d.txt").exists()


def test_remove_a_term(faces):
    assert faces.run(operation="remove_term", term="red hat")["state"] == "complete"
    assert (faces.text("a"), faces.text("b")) == ("zetxil in a", "zetxil, garden\n")


def test_set_replaces_and_creates(faces):
    images = [image_id("b.jpg"), image_id("d.jpg")]
    done = faces.run(
        operation="set", images=images, texts=["zetxil\nasleep", "zetxil é\n"]
    )
    assert done["state"] == "complete"
    # Only a file that had a final newline keeps one.
    assert (faces.text("b"), faces.text("d")) == ("zetxil\nasleep\n", "zetxil é")


def test_bytes_that_are_not_edited_stay(faces):
    (faces.folder / "a.txt").write_bytes(b"\xef\xbb\xbfred  one \r\ntwo\r\n")
    faces.run()
    assert (faces.folder / "a.txt").read_bytes() == b"blue  one \r\ntwo\r\n"


def test_a_caption_keeps_its_permissions(faces):
    (faces.folder / "a.txt").chmod(0o640)
    faces.run()
    assert (faces.folder / "a.txt").stat().st_mode & 0o777 == 0o640


def test_a_caption_that_two_pictures_share(faces):
    touch(faces.folder, "a.png")
    got = faces.plan()
    assert got["changes"] == 2
    row = next(r for r in got["images"] if "shared_with" in r)
    assert {row["image"], *row["shared_with"]} == {image_id("a.jpg"), image_id("a.png")}
    both = [image_id("a.jpg"), image_id("a.png")]
    with pytest.raises(Problem, match="share"):
        faces.plan("set", images=both, texts=["zetxil x", "zetxil y"])


def test_a_caption_in_a_subfolder(faces):
    touch(faces.folder / "sub", "a.jpg")
    (faces.folder / "sub" / "a.txt").write_text("a red boat", "utf-8")
    assert faces.run()["state"] == "complete"
    assert faces.text("sub/a") == "a blue boat"


# -- the trigger


@pytest.mark.parametrize("source", ["given", "job", "dataset", "placeholder"])
def test_the_trigger_is_not_removed_by_accident(faces, source):
    args = {"operation": "remove_term", "term": "zetxil"}
    if source == "given":
        args["trigger"] = "zetxil"
    elif source == "job":  # a job that trained on this folder knows its trigger
        faces.use("completed")
        faces.lab.configure("j5", trigger_word="zetxil")
    elif source == "dataset":
        faces.use("completed", trigger_word="zetxil")
    else:
        (faces.folder / "c.txt").write_text("[trigger] on a hill", "utf-8")
        args["term"] = "[trigger]"
    count = 1 if source == "placeholder" else 3
    with pytest.raises(Problem, match=f"trigger from {count} ") as refused:
        faces.plan(**args)
    assert "zetxil" not in str(refused.value)
    got = faces.plan(**args, allow_trigger_removal=True)
    assert got["trigger_removed"] == count


def test_a_plan_says_when_no_trigger_is_known(faces):
    assert any("trigger" in w for w in faces.plan()["warnings"])
    assert not any("trigger" in w for w in faces.plan(trigger="zetxil")["warnings"])


def test_a_caption_that_becomes_empty_and_boxes_are_warned_about(faces):
    (faces.folder / "c.txt").write_text("red", "utf-8")
    (faces.folder / "a.boxes.txt").write_text("[1, 2], [1, 2, 3, 4]", "utf-8")
    got = faces.plan("remove_term", term="red")
    assert any("1 caption" in w and "empty" in w for w in got["warnings"])
    assert any("boxes" in w for w in got["warnings"])


# -- files that are left alone


@pytest.mark.parametrize("kind", ["link", "large", "not utf-8", "folder"])
def test_a_caption_that_cannot_be_edited_is_refused(faces, kind):
    path = faces.folder / "a.txt"
    path.unlink()
    outside = faces.lab.root / "outside.txt"
    outside.write_text("a red secret", "utf-8")
    if kind == "link":
        path.symlink_to(outside)
    elif kind == "folder":
        path.mkdir()
    else:
        path.write_bytes(b"red " * CAPTION_LIMIT if kind == "large" else b"red \xe9")
    with pytest.raises(Problem, match="1 caption"):
        faces.plan()
    # Other pictures can still be edited.
    assert faces.run(images=[image_id("b.jpg")])["state"] == "complete"
    assert outside.read_text("utf-8") == "a red secret"


def test_an_edit_never_makes_a_caption_too_large(faces):
    (faces.folder / "a.txt").write_bytes(b"red " * (CAPTION_LIMIT // 4))
    with pytest.raises(Problem, match="64 KiB"):
        faces.plan()


def test_a_linked_dataset_is_refused(faces):
    plan = faces.plan()["plan_id"]
    outside = faces.lab.root / "outside"
    faces.folder.rename(outside)
    faces.folder.symlink_to(outside)
    for attempt in (faces.plan, lambda: faces.lab.run(plan)):
        with pytest.raises(Problem, match="link"):
            attempt()
    assert (outside / "a.txt").read_text("utf-8") == CAPTIONS["a"]


# -- between plan and run


@pytest.mark.parametrize(
    "change",
    [
        lambda f: (f / "c.txt").write_text("zetxil on a mill", "utf-8"),  # not planned
        lambda f: (f / "a.txt").write_text("zetxil in a Red hat", "utf-8"),
        lambda f: (f / "d.txt").write_text("new", "utf-8"),
        lambda f: (f / "c.txt").unlink(),
        lambda f: touch(f, "e.jpg"),
        lambda f: (f / "d.jpg").unlink(),
        lambda f: (f / "d.jpg").write_bytes(b"another"),
    ],
)
def test_a_change_after_the_plan_voids_it(faces, change):
    plan = faces.plan()["plan_id"]
    change(faces.folder)
    before = faces.files()
    with pytest.raises(Problem, match="changed after the plan"):
        faces.lab.run(plan)
    assert faces.files() == before
    assert faces.lab.workbench.list_experiments()["experiments"] == []


def test_a_change_during_the_backup_writes_nothing(faces, monkeypatch):
    make, before = caption_edit.make_backup, faces.files()

    def slow(*args):
        found = make(*args)
        (faces.folder / "c.txt").write_text("edited", "utf-8")
        return found

    monkeypatch.setattr(caption_edit, "make_backup", slow)
    done = faces.run()
    assert done["state"] == "failed" and done["requests"] == []
    assert faces.files() == before | {"c.txt": b"edited"}


def test_a_job_that_comes_during_the_backup_stops_the_run(faces, monkeypatch):
    make, before = caption_edit.make_backup, faces.files()

    def slow(*args):
        faces.use("queued")
        return make(*args)

    monkeypatch.setattr(caption_edit, "make_backup", slow)
    done = faces.run()
    assert done["state"] == "failed" and "other is queued" in done["detail"]
    assert done["requests"] == [] and faces.files() == before


def test_without_the_grant_nothing_is_written(faces, grant):
    grant("train_create", "train_start", "train_save", "train_stop")
    got, before = faces.plan(), faces.files()
    assert (got["needs_grant"], got["granted"]) == ("captions", False)
    with pytest.raises(Problem, match="captions"):
        faces.lab.run(got["plan_id"])
    assert faces.files() == before and not backups(faces.lab).exists()


def test_a_plan_runs_once(faces):
    plan = faces.plan(find="hat", replace_with="hat hat")["plan_id"]
    first = faces.lab.run(plan)
    assert faces.lab.run(plan) == first
    assert faces.text("a") == "zetxil in a red hat hat"


# -- jobs that use the folder


@pytest.mark.parametrize("status", ["queued", "running", "stopping"])
def test_a_job_that_uses_the_folder_blocks(faces, status):
    plan, before = faces.plan()["plan_id"], faces.files()
    faces.use(status)
    with pytest.raises(Problem, match="other"):
        faces.plan()
    assert faces.lab.run(plan)["state"] == "busy"
    assert faces.files() == before
    faces.lab.set("j5", status="completed")
    assert faces.lab.run(plan)["state"] == "complete"


@pytest.mark.parametrize("how", ["parent", "inside", "list", "dataset_path", "link"])
def test_every_way_to_name_the_folder_blocks(faces, how):
    link = faces.lab.root / "alias"
    link.symlink_to(faces.lab.datasets)
    faces.use(
        **{
            "parent": {"folder_path": str(faces.lab.datasets)},
            "inside": {"folder_path": f"{faces.folder}/sub"},
            "list": {"folder_path": ["/invented/x", f"{faces.folder}/"]},
            "dataset_path": {"folder_path": "/x", "dataset_path": str(faces.folder)},
            "link": {"folder_path": str(link / "faces")},
        }[how]
    )
    with pytest.raises(Problem, match="uses this dataset"):
        faces.plan()


def test_a_job_on_another_folder_does_not_block(faces):
    faces.use(folder_path=f"{faces.folder}2")
    touch(faces.lab.datasets / "faces2", "a.jpg")
    assert faces.run()["state"] == "complete"


@pytest.mark.parametrize("name", ["folder_path", "dataset_path"])
def test_a_job_that_reads_a_list_of_files_blocks(faces, name):
    """The list can name pictures of any folder, and it is not opened."""
    plan, index = faces.plan()["plan_id"], faces.lab.root / "index.json"
    index.write_text("{}", "utf-8")
    index.chmod(0)
    faces.use(**{name: str(index)})
    if name == "dataset_path":
        faces.lab.configure(
            "j5", datasets=[{"folder_path": None, "dataset_path": str(index)}]
        )
    with pytest.raises(Problem, match="may use this dataset.*list of files"):
        faces.plan()
    assert faces.lab.run(plan)["state"] == "busy"


@pytest.mark.parametrize("unclear", ["relative", "config"])
def test_a_job_whose_folder_is_not_known_blocks(faces, unclear):
    faces.use(folder_path="datasets/x")
    if unclear == "config":
        faces.lab.set("j5", job_config="{")
    with pytest.raises(Problem, match="may use this dataset"):
        faces.plan()


def test_a_caption_job_on_the_folder_blocks(faces):
    caption = {"path_to_caption": str(faces.folder)}
    config = {"config": {"name": "x", "process": [{"caption": caption}]}}
    faces.lab.fake.add_job(
        "writer", config=config, id="j6", status="running", job_type="caption"
    )
    with pytest.raises(Problem, match="writer"):
        faces.plan()


def test_a_stopped_job_blocks_while_its_process_lives(faces):
    faces.use("stopped")
    faces.lab.set("j5", pid=faces.lab.process().pid)
    with pytest.raises(Problem, match="process"):
        faces.plan()


# -- the backup, and a run that breaks off


def test_the_backup_is_complete_before_the_first_write(faces, monkeypatch):
    seen, write, store = [], caption_edit.write, faces.lab.workbench.store

    def watched(*args):
        [folder] = backups(faces.lab).iterdir()
        manifest = json.loads((folder / "manifest.json").read_text("utf-8"))
        copies = {n: (folder / "files" / n).read_bytes() for n in manifest["files"]}
        seen.append((manifest, copies, store.get("exp", folder.name), folder))
        write(*args)

    monkeypatch.setattr(caption_edit, "write", watched)
    before = faces.files()
    assert faces.run()["state"] == "complete"
    manifest, copies, record, folder = seen[0]
    assert copies == {n: before[n] for n in ("a.txt", "b.txt", "c.txt")}
    assert manifest["files"] == {n: sha(raw) for n, raw in copies.items()}
    assert [c["file"] for c in manifest["changes"]] == ["a.txt", "b.txt"]
    assert record["requests"] == [{"request": "write_captions", "outcome": "sent"}]
    assert record["result"]["backup"]["files"] == 3
    assert (
        folder.stat().st_mode & 0o777 == folder.parent.stat().st_mode & 0o777 == 0o700
    )


def test_a_linked_backup_folder_is_refused(faces):
    plan, before = faces.plan()["plan_id"], faces.files()
    outside = faces.lab.root / "outside"
    outside.mkdir()
    backups(faces.lab).symlink_to(outside)
    with pytest.raises(Problem, match="backups folder"):
        faces.plan()
    assert faces.lab.run(plan)["state"] == "failed"
    assert faces.files() == before and list(outside.iterdir()) == []


def test_a_backup_that_fails_writes_nothing(faces, monkeypatch):
    plan, before = faces.plan()["plan_id"], faces.files()

    def full(*args, **kwargs):
        raise OSError(28, "No space left")

    monkeypatch.setattr("atk_mcp.caption_backup.replace_at", full)
    done = faces.lab.run(plan)
    assert done["state"] == "failed" and "backup" in done["detail"]
    assert faces.files() == before


def after_first_write(monkeypatch, action):
    """Do something when the first caption is written and the second is not."""
    write, count = caption_edit.write, []

    def watched(*args):
        count.append(args)
        if len(count) == 2:
            action()
        write(*args)

    monkeypatch.setattr(caption_edit, "write", watched)


def test_a_caption_edited_during_the_run_is_left_alone(faces, monkeypatch):
    after_first_write(
        monkeypatch, lambda: (faces.folder / "b.txt").write_text("mine", "utf-8")
    )
    done = faces.run()
    assert done["state"] == "partial"
    assert done["result"]["done"] == [image_id("a.jpg")]
    assert done["result"]["remaining"] == [image_id("b.jpg")]
    assert faces.text("b") == "mine" and "blue" in faces.text("a")


def test_a_written_caption_that_is_overwritten_is_not_called_unwritten(
    faces, monkeypatch
):
    def spoil():
        for name in "ab":
            (faces.folder / f"{name}.txt").write_text("mine", "utf-8")

    after_first_write(monkeypatch, spoil)
    done = faces.run()
    assert done["state"] == "partial" and done["result"]["done"] == []


def test_another_caption_changed_during_the_run_is_reported(faces, monkeypatch):
    after_first_write(
        monkeypatch, lambda: (faces.folder / "c.txt").write_text("mine", "utf-8")
    )
    done = faces.run()
    assert done["state"] == "partial" and done["result"]["others_changed"] == 1


def test_a_folder_swapped_during_the_run_is_not_written(faces, monkeypatch):
    outside = faces.lab.root / "outside"
    touch(outside, "a.jpg")
    (outside / "b.txt").write_text(CAPTIONS["b"], "utf-8")

    def swap():
        faces.folder.rename(faces.lab.root / "moved")
        faces.folder.symlink_to(outside)

    after_first_write(monkeypatch, swap)
    done = faces.run()
    assert done["state"] in ("partial", "unknown")
    assert (outside / "b.txt").read_text("utf-8") == CAPTIONS["b"]


def test_another_folder_with_the_same_name_is_not_written(faces, monkeypatch):
    def swap():
        faces.folder.rename(faces.lab.root / "moved")
        faces.lab.dataset("faces", CAPTIONS)

    after_first_write(monkeypatch, swap)
    done = faces.run()
    assert done["state"] == "partial"
    assert faces.text("b") == CAPTIONS["b"]


def test_new_backup_folders_are_synced_before_the_first_write(faces, monkeypatch):
    """A folder's entry is in its parent, so a power cut could take a whole backup."""
    touch(faces.folder / "one" / "two", "a.jpg")
    (faces.folder / "one" / "two" / "a.txt").write_text("red", "utf-8")
    synced, sync, write = set(), os.fsync, caption_edit.write
    seen = []

    def watched(fd):
        about = os.fstat(fd)
        synced.add((about.st_dev, about.st_ino))
        sync(fd)

    def first(*args):
        seen.append(set(synced))
        write(*args)

    monkeypatch.setattr(os, "fsync", watched)
    monkeypatch.setattr(caption_edit, "write", first)
    key = faces.run()["experiment_id"]
    root = faces.lab.workbench.store.root
    place = backups(faces.lab) / key
    parents = [root.parent.parent, root.parent, root, root / "backups", place]
    parents += [place / "files", place / "files/one", place / "files/one/two"]
    for folder in parents:
        about = folder.stat()
        assert (about.st_dev, about.st_ino) in seen[0], folder


def test_a_write_that_may_not_last_is_unknown(faces, monkeypatch):
    """The rename is there, but the disk did not confirm the folder."""
    plan, write, sync = faces.plan()["plan_id"], caption_edit.write, os.fsync

    def failing(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError(5, "I/O error")
        sync(fd)

    def second(*args):
        if args[2] == "b.txt":
            monkeypatch.setattr(os, "fsync", failing)
        write(*args)

    monkeypatch.setattr(caption_edit, "write", second)
    done = faces.lab.run(plan)
    assert done["state"] == "unknown"
    assert (done["result"]["written"], done["result"]["uncertain"]) == (1, 1)
    assert faces.text("b") == "zetxil, blue hat, garden\n"


def test_a_failed_write_leaves_no_file_behind(faces, monkeypatch):
    before = faces.files()

    def refused(*args, **kwargs):
        raise PermissionError(13, "no")

    plan = faces.plan()["plan_id"]
    make = caption_edit.make_backup

    def then_refuse(*args):
        found = make(*args)
        monkeypatch.setattr(caption_files.os, "rename", refused)
        return found

    monkeypatch.setattr(caption_edit, "make_backup", then_refuse)
    done = faces.lab.run(plan)
    assert done["state"] == "failed" and faces.files() == before


@pytest.mark.parametrize("before_write", [True, False])
def test_a_server_that_dies_reads_back_as_unknown(faces, monkeypatch, before_write):
    """As after a power cut: the worker ends and stores nothing more."""
    plan, lab = faces.plan()["plan_id"], faces.lab
    store, put = lab.workbench.store, lab.workbench.store.put

    def die():
        monkeypatch.setattr(store, "put", lambda *args: None)
        raise SystemExit

    if before_write:
        monkeypatch.setattr(caption_edit, "make_backup", lambda *args: die())
    else:
        after_first_write(monkeypatch, die)
    monkeypatch.setattr(threading, "excepthook", lambda args: None)
    key = lab.workbench.run_experiment(plan)["experiment_id"]
    for thread in threading.enumerate():
        if thread.name == key:
            thread.join(20)
    monkeypatch.setattr(store, "put", put)
    lab.workbench = lab.new_workbench()
    got = lab.workbench.get_experiment(key)
    assert got["state"] == "unknown"
    ids = [image_id("a.jpg"), image_id("b.jpg")]
    split = 0 if before_write else 1
    assert got["result"]["as_planned"] == ids[:split]
    assert got["result"]["not_as_planned"] == ids[split:]
    assert ("no caption was written" in got["detail"]) is before_write
    assert lab.workbench.run_experiment(plan) == got  # never again
    assert ("blue" in faces.text("a")) is not before_write
    (faces.folder / "a.txt").unlink()
    faces.folder.rename(lab.root / "gone")
    assert lab.workbench.get_experiment(key)["result"]["as_planned"] is None


def test_a_record_holds_no_text(faces):
    text = json.dumps(faces.run())
    for private in ("zetxil", "blue", "a.txt", str(faces.lab.root)):
        assert private not in text


def test_a_start_and_an_edit_do_not_cross(faces):
    plan = faces.plan()["plan_id"]
    with faces.lab.workbench.store.lock():
        assert faces.lab.run(plan)["state"] == "busy"
    assert faces.lab.run(plan)["state"] == "complete"
