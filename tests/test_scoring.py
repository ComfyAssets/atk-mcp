"""score_samples with a stand-in for the helper, started as a real process. All invented."""

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from aitk_fake import touch
from conftest import UNCERTAIN, picture
from mcp import Client as McpClient

from atk_mcp import samples, scoring, server
from atk_mcp.client import Problem

FAKE = Path(__file__).with_name("fake_score_helper.py")
WITH, WITHOUT = {"prompt": "[trigger] on a hill"}, {"prompt": "a person on a hill"}


class Scores:
    """A finished job with samples at 0, 250, ..., 3000: prompt 0 has the trigger, 1 has not."""

    def __init__(self, lab, source: Path):
        self.lab, self.source, self.table = lab, source, {"scores": {}}
        self.job = lab.long_job
        self.dataset = lab.dataset("longset", {f"p{i:02}": None for i in range(30)})
        self.prompts(WITH, WITHOUT)
        folder = str(lab.datasets / "longset")
        lab.configure("j9", datasets=[{"folder_path": folder}])

    def prompts(self, *prompts):
        self.lab.configure("j9", sample={"samples": list(prompts)})

    def keep(self, *steps):
        """Remove the samples of all other steps."""
        for step in range(0, 3001, 250):
            if step not in steps:
                for prompt in (0, 1):
                    self.lab.remove_sample(step, prompt)

    def score(self, scores=None, **args) -> dict:
        self.table["scores"] = scores or {}
        (self.source / "table.json").write_text(json.dumps(self.table), "utf-8")
        return self.lab.workbench.score_samples(self.job, **args)

    def refused(self, **args) -> str:
        with pytest.raises(Problem) as error:
            self.score(**args)
        text = str(error.value)
        assert "/secret" not in text and str(self.lab.root) not in text
        return text

    @property
    def seen(self) -> dict:
        return json.loads((self.source / "seen.json").read_text("utf-8"))


@pytest.fixture
def scores(lab, tmp_path, monkeypatch):
    source, models = tmp_path / "source", tmp_path / "models"
    touch(source / "kikotools/tools/likeness_score", "logic.py")
    touch(models, "det_10g.onnx", "adaface_vit_base_webface4m.safetensors")
    monkeypatch.setenv("ATK_SCORE_PYTHON", sys.executable)
    monkeypatch.setenv("ATK_SCORE_SOURCE", str(source))
    monkeypatch.setenv("ATK_SCORE_MODELS", str(models))
    monkeypatch.setattr(scoring, "HELPER", FAKE)
    return Scores(lab, source)


def running(pid: int) -> bool:
    """Whether the process exists and is not only waiting to be collected."""
    shown = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, encoding="utf-8"
    ).stdout.strip()
    return bool(shown) and not shown.startswith("Z")


def rows(answer: dict) -> dict:
    return {
        row["step"]: (row["likeness"], row["bleed"], row["separation"])
        for row in answer["steps"]
    }


# -- the numbers


def test_likeness_bleed_and_separation_of_each_step(scores):
    scores.keep(250, 500)
    got = scores.score({"250_0": 0.5, "250_1": 0.1, "500_0": 0.6123, "500_1": 0.05})
    assert rows(got) == {250: (50.0, 10.0, 40.0), 500: (61.2, 5.0, 56.2)}
    assert got["steps"][0] | {"pictures": 2, "no_face": 0} == got["steps"][0]
    assert got["leads"] == [500]
    assert got["lines"] == {"match": 42.0, "borderline": 36.0}
    assert got["prompts"] == [
        {
            "prompt": 0,
            "triggered": True,
            "scores": [{"step": 250, "score": 50.0}, {"step": 500, "score": 61.2}],
        },
        {
            "prompt": 1,
            "triggered": False,
            "scores": [{"step": 250, "score": 10.0}, {"step": 500, "score": 5.0}],
        },
    ]
    assert got["references"] == {
        "dataset": "of the job",
        "used": 24,
        "no_face": 0,
        "unreadable": 0,
        "own_median": 71.2,
    }
    assert got["problems"] == [] and len(got["caveats"]) == 4
    assert got["scored"] is True and got["steps_left_out"] == []


def test_a_step_is_the_mean_over_its_prompts(scores):
    scores.keep(250)
    picture(scores.lab.sample(250, 2))
    scores.prompts(WITH, WITHOUT, WITH)
    got = scores.score({"250_0": 0.4, "250_1": 0.0, "250_2": 0.6})
    assert rows(got) == {250: (50.0, 0.0, 50.0)}


def test_a_picture_without_a_face_is_counted_and_not_averaged(scores):
    scores.keep(250, 500)
    got = scores.score({"250_0": None, "250_1": 0.1, "500_0": 0.5, "500_1": None})
    assert rows(got) == {250: (None, 10.0, None), 500: (50.0, None, None)}
    assert [row["no_face"] for row in got["steps"]] == [1, 1]
    assert got["prompts"][0]["scores"][0] == {"step": 250, "score": None}
    assert got["leads"] == []


def test_leads_need_the_match_line(scores):
    scores.keep(250, 500)
    below = {"250_0": 0.41, "250_1": -0.2, "500_0": 0.42, "500_1": 0.3}
    assert scores.score(below)["leads"] == [500]
    assert scores.score(below | {"500_0": 0.4})["leads"] == []


def test_ties_are_all_leads(scores):
    scores.keep(250, 500, 750)
    same = {"250_0": 0.6, "250_1": 0.1, "500_0": 0.7, "500_1": 0.2, "750_0": 0.5}
    assert scores.score(same)["leads"] == [250, 500]


def test_no_face_at_all_without_the_trigger_is_said(scores):
    scores.keep(250)
    got = scores.score({"250_0": 0.6, "250_1": None})
    assert got["leads"] == [] and "bleed" in " ".join(got["problems"])


def test_without_a_trigger_everything_is_bleed(scores):
    scores.lab.configure("j9", trigger_word=None)
    scores.keep(250)
    got = scores.score({"250_0": 0.6, "250_1": 0.2})
    assert rows(got) == {250: (None, 40.0, None)}
    assert [p["triggered"] for p in got["prompts"]] == [False, False]
    assert "cannot be told from bleed" in " ".join(got["problems"])


def test_the_trigger_is_found_after_the_trainers_own_replacements(scores):
    # The trainer puts the job's name for [name] first, then the trigger for [trigger].
    scores.keep(250)
    picture(scores.lab.sample(250, 2))
    scores.prompts({"prompt": "[name] on a hill"}, {"prompt": "oldtrigger"}, WITHOUT)
    got = scores.score()
    assert [p["triggered"] for p in got["prompts"]] == [False, True, False]
    scores.lab.configure("j9", trigger_word="[name]")
    assert [p["triggered"] for p in scores.score()["prompts"]] == [True, False, False]


def test_only_the_positive_text_of_a_prompt_counts(scores):
    # The trainer cuts the options off after it has put in the trigger.
    scores.keep(250)
    picture(scores.lab.sample(250, 2))
    texts = ("portrait --n [trigger]", "[trigger] --n blurry", "hill --p2 oldtrigger")
    scores.prompts(*({"prompt": text} for text in texts))
    assert [p["triggered"] for p in scores.score()["prompts"]] == [False, True, False]


def test_the_older_list_of_prompts_is_read(scores):
    old = {"samples": None, "prompts": ["oldtrigger on a hill", "a hill"]}
    scores.lab.configure("j9", sample=old)
    assert [p["triggered"] for p in scores.score()["prompts"]] == [True, False]


def test_a_prompt_that_the_job_no_longer_has_counts_for_neither(scores):
    scores.prompts(WITH)
    scores.keep(250)
    got = scores.score({"250_0": 0.6, "250_1": 0.9})
    assert rows(got) == {250: (60.0, None, None)}
    assert got["prompts"][1]["triggered"] is None
    assert any("no longer" in text for text in got["problems"])


def test_other_prompts_for_the_first_samples_are_left_out(scores):
    scores.lab.configure("j9", first_sample={"prompts": ["a hill"]})
    got = scores.score()
    assert got["steps"][0]["step"] == 250
    assert any("first_sample" in text for text in got["problems"])


# -- which pictures


def test_references_are_spread_over_the_dataset(scores):
    scores.score()
    names = [Path(r["path"]).name for r in scores.seen["request"]["references"]]
    assert len(names) == 24 and names == sorted(names)
    assert (names[0], names[-1]) == ("p00.jpg", "p29.jpg")


def test_another_dataset_can_be_given(scores):
    other = scores.lab.dataset("other", {"one": None, "two": None})
    got = scores.score(dataset=other)
    assert got["references"]["used"] == 2
    assert got["references"]["dataset"] == other


def test_links_and_large_files_are_never_sent(scores, monkeypatch):
    lab = scores.lab
    touch(lab.root / "private", "photo.jpg")
    other = lab.dataset("other", {"one": None})
    (lab.datasets / "other" / "two.jpg").symlink_to(lab.root / "private/photo.jpg")
    scores.keep(250, 500)
    monkeypatch.setattr(scoring, "PICTURE_LIMIT", 5000)
    lab.sample(250, 0).write_bytes(b"x" * 5001)
    (lab.datasets / "other" / "big.png").write_bytes(b"x" * 5001)
    got = scores.score(dataset=other)
    sent = scores.seen["request"]
    assert [Path(r["path"]).name for r in sent["references"]] == ["one.jpg"]
    assert len(sent["images"]) == 3 and got["steps"][0]["pictures"] == 1
    assert any(text.startswith("1 sample ") for text in got["problems"])


def test_a_picture_that_the_helper_cannot_read_is_reported(scores):
    scores.keep(250, 500)
    got = scores.score({"250_0": "unreadable"})
    assert [row["pictures"] for row in got["steps"]] == [1, 2]
    assert any(text.startswith("1 sample ") for text in got["problems"])


def test_a_long_run_is_thinned_and_says_so(scores, monkeypatch):
    monkeypatch.setattr(scoring, "SAMPLE_LIMIT", 10)
    got = scores.score()
    shown = [row["step"] for row in got["steps"]]
    assert shown == [0, 750, 1500, 2250, 3000]
    assert set(shown) | set(got["steps_left_out"]) == set(range(0, 3001, 250))
    assert len(scores.seen["request"]["images"]) == 10


def test_the_limits_of_the_design():
    assert (scoring.SAMPLE_LIMIT, scoring.REFERENCE_LIMIT) == (120, 24)
    assert (scoring.SECONDS, scoring.SECONDS_PER_PICTURE) == (60, 2)
    assert scoring.PICTURE_LIMIT == 32 * 1024**2


def test_chosen_steps_are_scored_or_refused(scores, monkeypatch):
    got = scores.score(steps=[500, 250])
    assert [row["step"] for row in got["steps"]] == [250, 500]
    assert "251" in scores.refused(steps=[251])
    monkeypatch.setattr(scoring, "SAMPLE_LIMIT", 3)
    assert "at most 3" in scores.refused(steps=[250, 500])
    assert "at most 3" in scores.refused()  # not even the first and the last step


def test_a_job_without_samples(scores):
    scores.lab.remove_all_samples()
    assert "no still pictures" in scores.refused()


@pytest.mark.parametrize(
    "datasets",
    [
        [],
        ["x"],
        [{"folder_path": "{root}/longset"}, {"folder_path": "{root}/longset"}],
        [{"folder_path": ["{root}/longset"]}],
        [{"folder_path": "{root}/longset", "dataset_path": "{root}/other"}],
        [{"folder_path": "{root}"}],
        [{"folder_path": "{root}/../private"}],
        [{"folder_path": "{root}/link"}],
        [{"folder_path": "{root}/inner"}],
        [{"folder_path": "{root}/inner/below"}],
        [{"folder_path": "{root}/longset/../longset"}],
        [{"folder_path": "{root}/gone"}],
        [{"folder_path": "longset"}],
        [{"folder_path": "bad\0name"}],
        [{"folder_path": None}],
    ],
)
def test_the_caller_names_the_dataset_when_the_job_does_not(scores, datasets):
    lab = scores.lab
    touch(lab.root / "private", "photo.jpg")
    (lab.datasets / "link").symlink_to(lab.root / "private")
    touch(lab.datasets / "longset" / "below", "more.jpg")
    (lab.datasets / "inner").symlink_to(lab.datasets / "longset")
    filled = json.loads(json.dumps(datasets).replace("{root}", str(lab.datasets)))
    lab.configure("j9", datasets=filled)
    assert "list_datasets" in scores.refused()
    assert scores.score(dataset=scores.dataset)["references"]["used"] == 24


def test_a_datasets_folder_behind_a_link_works(scores):
    # The person's own choice in AI Toolkit's settings, also when the job has the real path.
    lab = scores.lab
    (lab.root / "shortcut").symlink_to(lab.datasets)
    lab.fake.settings["DATASETS_FOLDER"] = str(lab.root / "shortcut")
    assert scores.score()["references"]["used"] == 24
    linked = str(lab.root / "shortcut" / "longset")
    lab.configure("j9", datasets=[{"folder_path": linked}])
    assert scores.score()["references"]["used"] == 24


def test_a_dataset_without_usable_pictures(scores):
    empty = scores.lab.dataset("empty", {})
    (scores.lab.datasets / "empty").mkdir(exist_ok=True)
    assert "no pictures" in scores.refused(dataset=empty)


def test_doubts_about_the_samples_are_reported(scores):
    scores.lab.misplace("j9", *UNCERTAIN[0])
    picture(scores.lab.samples / "1766800000000__000000250_0.jpg")
    problems = " ".join(scores.score()["problems"])
    assert samples.ELSEWHERE in problems and "earlier run" in problems


# -- the helper


def test_how_the_helper_is_started(scores, monkeypatch):
    monkeypatch.setenv("ATK_TOKEN", "made-up-token")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    got = scores.score()
    seen = scores.seen
    assert seen["isolated"] == 1
    assert seen["environment"]["CUDA_VISIBLE_DEVICES"] == ""
    assert "ATK_TOKEN" not in seen["environment"]
    request = seen["request"]
    assert set(request) == {"source", "detector", "adaface", "references", "images"}
    ids = [item["id"] for item in request["references"] + request["images"]]
    assert len(set(ids)) == len(ids) == 24 + 26
    text = json.dumps(got)
    for private in (str(scores.lab.root), ".jpg", "hill", "oldtrigger", "longset"):
        assert private not in text
    assert scores.lab.fake.acts == []


def test_a_helper_that_hangs_is_stopped(scores, monkeypatch):
    monkeypatch.setattr(scoring, "SECONDS", 1)
    monkeypatch.setattr(scoring, "SECONDS_PER_PICTURE", 0)
    scores.table["mode"] = "hang"
    began = time.monotonic()
    assert "longer than 1 s" in scores.refused()
    assert time.monotonic() - began < 20


def test_a_program_started_by_a_wrapper_is_stopped_too(scores, monkeypatch, tmp_path):
    wrapper = tmp_path / "python"
    wrapper.write_text(f'#!/bin/sh\n"{sys.executable}" "$@"\nexit $?\n', "utf-8")
    wrapper.chmod(0o755)
    monkeypatch.setenv("ATK_SCORE_PYTHON", str(wrapper))
    assert scores.score()["scored"] is True
    monkeypatch.setattr(scoring, "SECONDS", 1)
    monkeypatch.setattr(scoring, "SECONDS_PER_PICTURE", 0)
    scores.table["mode"] = "hang"
    began = time.monotonic()
    assert "longer than" in scores.refused()
    assert time.monotonic() - began < 20


@pytest.mark.skipif(os.name == "nt", reason="POSIX process groups")
@pytest.mark.parametrize("prefix", ["", "setsid "])
def test_a_wrapper_that_leaves_its_child_behind(scores, monkeypatch, tmp_path, prefix):
    """The child holds the pipe. One that left the group cannot be ended, only left alone."""
    if prefix and not shutil.which("setsid"):
        pytest.skip("no setsid here")
    wrapper, pid = tmp_path / "python", tmp_path / "pid"
    script = tmp_path / "child"
    script.write_text(f"echo $$ > '{pid}'\nexec sleep 30\n", "utf-8")
    wrapper.write_text(f"#!/bin/sh\n{prefix}sh '{script}' &\nexit 0\n", "utf-8")
    wrapper.chmod(0o755)
    monkeypatch.setenv("ATK_SCORE_PYTHON", str(wrapper))
    monkeypatch.setattr(scoring, "SECONDS", 1)
    monkeypatch.setattr(scoring, "SECONDS_PER_PICTURE", 0)
    monkeypatch.setattr(scoring, "GRACE", 1)
    began = time.monotonic()
    assert "longer than" in scores.refused()
    assert time.monotonic() - began < 10
    child = int(pid.read_text("utf-8"))
    if prefix:
        os.kill(child, signal.SIGKILL)
        return
    for _ in range(50):
        if not running(child):
            return
        time.sleep(0.1)
    raise AssertionError("the child still runs")


@pytest.mark.parametrize(
    ("mode", "said"),
    [
        ("flood", "too long"),
        ("garbage", "cannot be read"),
        ("exit", "exit code 7"),
        ("imports", "ATK_SCORE_PYTHON"),
        ("models", "ATK_SCORE_MODELS"),
        ("no_reference_faces", "No face"),
        ("/secret/code", "failed"),
    ],
)
def test_a_helper_that_fails(scores, mode, said):
    scores.table["mode"] = mode
    assert said in scores.refused()


def test_only_known_kinds_of_errors_are_shown(scores):
    scores.table |= {"mode": "imports", "kind": "import error"}
    assert "(import error)" in scores.refused()
    for kind in ("SecretWord", "/secret/kind", ["import error"], 5):
        scores.table["kind"] = kind
        text = scores.refused()
        assert text.endswith("(other)") and "Secret" not in text


@pytest.mark.parametrize(
    "reply",
    [
        {"scores": {}},
        {"scores": {"/secret/id": 0.5}},
        {"scores": "none"},
        {"unreadable": ["s0"]},
        {"lines": {"match": float("nan"), "borderline": 0.36}},
        {"references": {"used": 1}},
        {"extra": "/secret/place"},
    ],
)
def test_an_answer_that_does_not_fit_is_refused(scores, reply):
    scores.table["reply"] = reply
    assert "cannot be read" in scores.refused()


@pytest.mark.parametrize("value", [5, "0.5", True, float("nan")])
def test_a_score_that_is_no_similarity_is_refused(scores, value):
    with pytest.raises(Problem, match="cannot be read"):
        scores.score({"250_0": value})


def test_a_python_that_cannot_be_started(scores, monkeypatch, tmp_path):
    broken = tmp_path / "python"
    broken.write_text("#!/secret/nothing\n", "utf-8")
    broken.chmod(0o755)
    monkeypatch.setenv("ATK_SCORE_PYTHON", str(broken))
    assert "ATK_SCORE_PYTHON" in scores.refused()


# -- the settings


@pytest.mark.parametrize("name", ["PYTHON", "SOURCE", "MODELS"])
@pytest.mark.parametrize("value", ["", "relative/place", "/secret/place"])
def test_a_missing_or_wrong_setting_is_named_and_is_no_error(
    scores, monkeypatch, name, value
):
    monkeypatch.setenv(f"ATK_SCORE_{name}", value)
    got = scores.score()
    assert got["scored"] is False and f"ATK_SCORE_{name}" in got["detail"]
    assert "/secret" not in json.dumps(got)
    assert not (scores.source / "seen.json").exists()


def test_all_missing_settings_are_named(scores, monkeypatch):
    for name in ("PYTHON", "SOURCE", "MODELS"):
        monkeypatch.delenv(f"ATK_SCORE_{name}")
    detail = scores.score()["detail"]
    assert all(f"ATK_SCORE_{n}" in detail for n in ("PYTHON", "SOURCE", "MODELS"))


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
def test_a_python_that_is_no_program(scores, monkeypatch, tmp_path):
    touch(tmp_path, "plain")
    monkeypatch.setenv("ATK_SCORE_PYTHON", str(tmp_path / "plain"))
    assert "ATK_SCORE_PYTHON" in scores.score()["detail"]


# -- as a tool


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_the_tool_checks_its_arguments(scores):
    scores.score()
    async with McpClient(server.build(scores.lab.workbench)) as client:
        good = {"job": scores.job, "steps": [250]}
        result = await client.call_tool("score_samples", good)
        assert not result.is_error
        assert result.structured_content["steps"][0]["step"] == 250
        for bad in (
            {"job": "longrun"},
            {"dataset": "longset"},
            {"steps": []},
            {"steps": [-1]},
            {"steps": ["0"]},
            {"steps": list(range(121))},
            {"folder": "x"},
        ):
            result = await client.call_tool("score_samples", good | bad)
            assert result.is_error, bad
            assert "Invalid tool arguments" in result.content[0].text
