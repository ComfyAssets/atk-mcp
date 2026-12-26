"""list_datasets, and what a plan counts in a dataset."""

import json

import pytest
from aitk_fake import touch

from atk_mcp.client import Problem
from atk_mcp.datasets import CAPTION_BATCH


def test_datasets_are_listed_with_counts_and_no_path(lab):
    mine = lab.pictures
    lab.dataset("boats", {"a": "a boat"})
    (lab.datasets / "boats" / "clip.mp4").write_bytes(b"x")
    got = lab.workbench.list_datasets()
    assert [(d["name"], d["pictures"], d["other_files"]) for d in got["datasets"]] == [
        ("boats", 1, 1),
        ("mabel", 3, 0),
    ]
    assert got["datasets"][1]["dataset"] == mine
    assert str(lab.root) not in json.dumps(got) and "a boat" not in json.dumps(got)


def test_a_linked_dataset_is_not_offered(lab):
    assert lab.pictures
    (lab.datasets / "linked").symlink_to(lab.datasets / "mabel")
    got = lab.workbench.list_datasets()
    assert [d["name"] for d in got["datasets"]] == ["mabel"]
    assert "link" in got["problems"][0]


def test_a_dataset_that_became_a_link_is_refused(lab):
    assert lab.pictures
    (lab.datasets / "mabel").rename(lab.root / "elsewhere")
    (lab.datasets / "mabel").symlink_to(lab.root / "elsewhere")
    with pytest.raises(Problem, match="link"):
        lab.plan_new(from_job=lab.done_job)


def test_a_relative_datasets_folder_is_refused(lab):
    assert lab.pictures
    lab.fake.settings["DATASETS_FOLDER"] = "datasets"
    lab.fake.list_datasets = lambda: pytest.fail("asked before the check")
    with pytest.raises(Problem, match="relative"):
        lab.workbench.list_datasets()
    with pytest.raises(Problem, match="relative"):
        lab.plan_new(from_job=lab.done_job)


def test_a_dataset_that_is_gone(lab):
    assert lab.pictures
    (lab.datasets / "mabel").rename(lab.datasets / "renamed")
    with pytest.raises(Problem, match="List the datasets again"):
        lab.plan_new(from_job=lab.done_job)


def test_a_dataset_without_pictures_is_refused(lab):
    empty = lab.dataset("empty", {})
    (lab.datasets / "empty" / "clip.mp4").write_bytes(b"x")  # not for an image model
    with pytest.raises(Problem, match="no pictures"):
        lab.plan_new(from_job=lab.done_job, dataset=empty)


def test_captions_are_counted_in_batches(lab):
    count = CAPTION_BATCH + 1
    many = lab.dataset("many", {f"p{n}": "zetxil" for n in range(count)})
    got = lab.plan_new(from_job=lab.done_job, dataset=many)
    assert got["dataset"]["captions_with_trigger"] == count
    assert lab.fake.calls.count(("POST", "/api/caption/getBatch")) == 2


def test_a_missing_datasets_folder_is_not_created(lab):
    with pytest.raises(Problem, match="datasets folder was not found"):
        lab.workbench.list_datasets()
    assert not lab.datasets.exists()
    lab.datasets.write_text("a file", "utf-8")
    with pytest.raises(Problem, match="datasets folder was not found"):
        lab.workbench.list_datasets()
    assert ("GET", "/api/datasets/list") not in lab.fake.calls


def test_only_what_the_trainer_reads_is_counted(lab):
    handle = lab.dataset("tree", {"a": "zetxil"})
    folder, outside = lab.datasets / "tree", lab.root / "outside"
    touch(outside, "b.jpg", "c.jpg")
    touch(folder / "sub", "d.JPG", ".hidden.jpg", "notes.txt")
    touch(folder / ".thumbs", "a.jpg")
    touch(folder / "_controls", "a.jpg")
    (folder / "linked").symlink_to(outside)
    (folder / "again").symlink_to(folder / "sub")
    (folder / "e.jpg").symlink_to(outside / "b.jpg")  # the loader does follow this one
    got = lab.plan_new(from_job=lab.done_job, dataset=handle)
    assert got["dataset"]["pictures"] == 3
    assert got["dataset"]["linked_folders"] == 2
    assert any("2 linked sub-folders" in w for w in got["warnings"])
    listed = lab.workbench.list_datasets()["datasets"]
    tree = next(d for d in listed if d["name"] == "tree")
    assert (tree["pictures"], tree["linked_folders"]) == (3, 2)


def test_captions_that_cannot_be_read_are_a_problem(lab, monkeypatch):
    assert lab.pictures
    monkeypatch.setattr(lab.client, "ask", lambda path, body: None)
    with pytest.raises(Problem, match="cannot be read"):
        lab.plan_new(from_job=lab.done_job)
