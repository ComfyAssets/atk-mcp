"""list_datasets, and what a plan counts in a dataset."""

import json

import pytest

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


@pytest.mark.parametrize("reply", [None, {}, {"root": "/other/", "images": ["a.jpg"]}])
def test_an_unknown_picture_list_is_a_problem(lab, monkeypatch, reply):
    assert lab.pictures
    monkeypatch.setattr(lab.client, "ask", lambda path, body: reply)
    with pytest.raises(Problem, match="cannot be read"):
        lab.workbench.list_datasets()
