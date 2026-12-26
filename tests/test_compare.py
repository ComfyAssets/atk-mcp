"""compare_jobs: two trainings on their own samples, with a stand-in for the helper. All invented."""

import json

import pytest
from conftest import picture
from mcp import Client as McpClient

from atk_mcp import compare, known, matching, scoring, server
from atk_mcp.client import Problem
from atk_mcp.template import default_job_config

WITH, WITHOUT = "[trigger] on a hill", "a person on a hill"
SAMPLE = {"seed": 42, "walk_seed": True, "sample_steps": 25, "guidance_scale": 4}
SAMPLE |= {"width": 1024, "height": 1024, "sampler": "flowmatch"}


class Two:
    """Two finished jobs of the same recipe: prompt 0 has the trigger, prompt 1 has not."""

    def __init__(self, lab, source):
        self.lab, self.source, self.scores, self.steps = lab, source, {}, {}
        self.dataset = lab.dataset("firstset", {"p1": None, "p2": None})
        self.other_dataset = lab.dataset("secondset", {"q1": None})
        for key, name in (("a", "firstrun"), ("b", "secondrun")):
            lab.job(key, name, status="completed", step=1000, total_steps=1000)
            self.sampled(key, 500, 1000)
            self.prompts(key, WITH, WITHOUT)
            folder = str(lab.datasets / "firstset")
            self.set(key, sample=SAMPLE, datasets=[{"folder_path": folder}])
        self.job = lab.workbench.job_handle("a")
        self.other = lab.workbench.job_handle("b")

    def set(self, key, **parts):
        self.lab.configure(key, **parts)

    def prompts(self, key, *prompts):
        items = [{"prompt": p} if isinstance(p, str) else p for p in prompts]
        self.set(key, sample={"samples": items})

    def sampled(self, key, *steps, prompts=(0, 1)):
        """Give the job these samples and no others."""
        folder = self.lab.training / self.lab.fake.jobs[key]["name"] / "samples"
        for path in folder.glob("*"):
            path.unlink()
        for step in steps:
            for n in prompts:
                made = 1766700000000 + step * 1000 + n
                picture(folder / f"{made}__{step:09}_{n}.jpg", size=(8, 8))

    def score(self, key, cells: dict):
        name = self.lab.fake.jobs[key]["name"]
        self.scores |= {f"{name}/{cell}": value for cell, value in cells.items()}

    def compare(self, **args) -> dict:
        table = json.dumps({"scores": self.scores})
        (self.source / "table.json").write_text(table, "utf-8")
        got = self.lab.workbench.compare_jobs(
            **{"job": self.job, "compare_to": self.other} | args
        )
        text = json.dumps(got, allow_nan=False)
        private = (
            "hill",
            "trigger on",
            "oldtrigger",
            "zetxil",
            "firstrun",
            "secondrun",
        )
        private += ("firstset", "secondset", ".jpg", str(self.lab.root), "invented")
        assert [word for word in private if word in text] == []
        return got

    @property
    def request(self) -> dict:
        return json.loads((self.source / "seen.json").read_text("utf-8"))["request"]


@pytest.fixture
def two(lab, score_source):
    return Two(lab, score_source)


def result(got: dict) -> str:
    return got["verdict"]["result"]


def settings(got: dict) -> list:
    return got["matched"]["settings"]["differences"]


# -- matched samples


def test_a_better_job_is_seen_at_the_last_and_at_the_best_step(two):
    two.score("a", {"500_0": 0.7, "500_1": 0.1, "1000_0": 0.6, "1000_1": 0.05})
    two.score("b", {"500_0": 0.45, "500_1": 0.1, "1000_0": 0.5, "1000_1": 0.2})
    got = two.compare()
    assert got["scored"] is True and result(got) == "observed_difference"
    assert got["matched"] == {
        "prompts": [
            {"prompt": 0, "triggered": True},
            {"prompt": 1, "triggered": False},
        ],
        "unmatched": [],
        "settings": {"matched": True, "differences": []},
    }
    assert got["paired"] == [
        {
            "prompt": 0,
            "triggered": True,
            "differences": [
                {"step": 500, "difference": 25.0},
                {"step": 1000, "difference": 10.0},
            ],
        },
        {
            "prompt": 1,
            "triggered": False,
            "differences": [
                {"step": 500, "difference": 0.0},
                {"step": 1000, "difference": -15.0},
            ],
        },
    ]
    last, best = got["summary"]["last"], got["summary"]["best"]
    assert last == {
        "job_step": 1000,
        "compare_to_step": 1000,
        "comparable": True,
        "reason": None,
        "triggered": {
            "pairs": 1,
            "without_score": 0,
            "mean_difference": 10.0,
            "wins": {"job": 1, "compare_to": 0, "even": 0},
        },
        "untriggered": {
            "pairs": 1,
            "without_score": 0,
            "mean_difference": -15.0,
            "wins": {"job": 1, "compare_to": 0, "even": 0},
        },
        "separation_difference": 25.0,
    }
    assert (best["job_step"], best["compare_to_step"]) == (500, 1000)
    assert best["triggered"]["mean_difference"] == 20.0
    assert best["untriggered"]["mean_difference"] == -10.0
    assert got["verdict"]["better"]["last"] == {
        "job": ["likeness", "bleed", "separation"],
        "compare_to": [],
    }
    assert [r["likeness"] for r in got["scores"]["job"]] == [70.0, 60.0]
    assert [r["bleed"] for r in got["scores"]["compare_to"]] == [10.0, 20.0]
    assert two.lab.fake.acts == []


def test_each_side_can_be_better_at_something(two):
    two.score("a", {"1000_0": 0.7, "1000_1": 0.4})
    two.score("b", {"1000_0": 0.6, "1000_1": 0.1})
    better = two.compare()["verdict"]["better"]["last"]
    assert better == {"job": ["likeness"], "compare_to": ["bleed", "separation"]}


def test_within_three_points_there_is_no_clear_difference(two):
    two.score("a", {"500_0": 0.5, "1000_0": 0.53})
    two.score("b", {"500_0": 0.5, "1000_0": 0.5})
    got = two.compare()
    assert result(got) == "no_clear_difference" and "better" not in got["verdict"]
    assert got["summary"]["last"]["triggered"]["wins"]["even"] == 1
    two.score("a", {"1000_0": 0.531})
    assert result(two.compare()) == "observed_difference"


def test_pairs_that_cancel_out_are_no_agreement(two):
    for key in ("a", "b"):
        two.prompts(key, WITH, "[trigger] in a boat")
    two.score("a", {"500_0": 0.6, "500_1": 0.5, "1000_0": 0.6, "1000_1": 0.5})
    two.score("b", {"500_0": 0.5, "500_1": 0.6, "1000_0": 0.5, "1000_1": 0.6})
    got = two.compare()
    assert result(got) == "observed_difference"
    assert got["verdict"]["better"]["last"] == {"job": [], "compare_to": []}
    assert "on average" in got["verdict"]["detail"]


def test_different_trigger_words_match(two):
    two.set("a", trigger_word="zetxil")
    two.prompts("a", "zetxil on a hill", WITHOUT)
    two.prompts("b", "oldtrigger on a hill", WITHOUT)
    got = two.compare()
    assert len(got["matched"]["prompts"]) == 2 and got["paired"]
    # The prompts differ only by the word, so they are no difference of their own.
    assert got["recipe_differences"] == [
        {"setting": "trigger_word", "value": "differs"}
    ]


def test_another_scene_does_not_match(two):
    two.prompts("b", "[trigger] in a boat", WITHOUT)
    got = two.compare()
    assert [p["prompt"] for p in got["matched"]["prompts"]] == [1]
    assert got["matched"]["unmatched"] == [{"prompt": 0, "reason": matching.OTHER_TEXT}]
    assert [p["prompt"] for p in got["paired"]] == [1]


def test_the_trigger_on_one_side_only_does_not_match(two):
    two.prompts("b", "a person on a hill", WITHOUT)
    got = two.compare()
    assert got["matched"]["unmatched"] == [
        {"prompt": 0, "reason": matching.ONE_TRIGGER}
    ]


def test_the_same_text_with_a_trigger_in_one_job_only_does_not_match(two):
    two.set("a", trigger_word="person")
    got = two.compare()
    assert {"prompt": 1, "reason": matching.ONE_TRIGGER} in got["matched"]["unmatched"]


def test_a_prompt_that_only_one_job_has(two):
    two.prompts("a", WITH, WITHOUT, "a boat")
    two.prompts("b", WITH)
    assert two.compare()["matched"]["unmatched"] == [
        {"prompt": 1, "reason": matching.ONE_JOB},
        {"prompt": 2, "reason": matching.ONE_JOB},
    ]


def test_pictures_of_a_prompt_that_both_jobs_lost(two):
    for key in ("a", "b"):
        two.prompts(key, WITH)
    got = two.compare()
    assert got["matched"]["unmatched"] == [{"prompt": 1, "reason": matching.NO_TEXT}]


def test_no_matching_prompt_at_all(two):
    two.prompts("b", "[trigger] in a boat", "a red kite")
    got = two.compare()
    assert result(got) == "unmatched"
    assert got["paired"] == [] and got["summary"] is None
    assert got["scores"]["job"] and got["scores"]["compare_to"]


# -- the sample settings


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("seed", 43),
        ("walk_seed", False),
        ("sample_steps", 30),
        ("guidance_scale", 4.5),
        ("width", 768),
        ("height", 768),
        ("sampler", "ddpm"),
    ],
)
def test_a_different_sample_setting_is_named_and_stops_the_pairing(two, name, value):
    two.set("b", sample={name: value})
    got = two.compare()
    assert result(got) == "unmatched_settings"
    entry = {"setting": name, "prompt": None, "job": SAMPLE[name], "compare_to": value}
    assert settings(got)[0] == entry
    assert got["paired"] == [] and got["summary"] is None
    assert got["scores"]["job"] and got["scores"]["compare_to"]


@pytest.mark.parametrize(
    "item",
    [{"prompt": WITH, "seed": 7}, {"prompt": f"{WITH} --d 7"}, f"{WITH} --seed 7"],
)
def test_a_seed_of_one_prompt_counts(two, item):
    two.prompts("b", item, WITHOUT)
    got = two.compare()
    assert result(got) == "unmatched_settings"
    entry = {"setting": "seed", "prompt": 0, "job": 42, "compare_to": 7}
    assert settings(got) == [entry]


def test_without_walk_seed_a_prompts_seed_stays_for_the_next_ones(two):
    # The trainer's loop keeps the last seed that a prompt named.
    for key in ("a", "b"):
        two.set(key, sample={"walk_seed": False})
    two.prompts("b", {"prompt": "[trigger] in a boat", "seed": 7}, WITHOUT)
    entry = {"setting": "seed", "prompt": 1, "job": 42, "compare_to": 7}
    assert settings(two.compare()) == [entry]


def test_an_override_of_an_unmatched_prompt_does_not_matter(two):
    two.prompts("b", {"prompt": "[trigger] in a boat", "width": 512}, WITHOUT)
    assert two.compare()["matched"]["settings"]["matched"] is True


def test_an_override_that_repeats_the_setting_is_no_difference(two):
    two.prompts("b", {"prompt": WITH, "seed": 42, "width": 1024.0}, WITHOUT)
    assert two.compare()["matched"]["settings"]["matched"] is True


def test_a_setting_that_is_not_set_has_the_trainers_default(two):
    for key in ("a", "b"):
        two.set(key, sample={"width": 512})
    config = json.loads(two.lab.fake.jobs["b"]["job_config"])
    del config["config"]["process"][0]["sample"]["width"]
    two.lab.fake.jobs["b"]["job_config"] = json.dumps(config)
    got = two.compare()
    assert got["matched"]["settings"]["matched"] is True
    # The configs still differ, and that is said.
    entry = {"setting": "sample.width", "job": 512, "compare_to": "not set"}
    assert got["recipe_differences"] == [entry]


def test_a_random_seed_never_matches(two):
    for key in ("a", "b"):
        two.set(key, sample={"seed": -1, "walk_seed": False})
    got = two.compare()
    assert result(got) == "unmatched_settings"
    assert settings(got)[0] == {
        "setting": "seed",
        "prompt": 0,
        "job": "random",
        "compare_to": "random",
    }


def test_a_different_negative_prompt_is_named_without_its_text(two):
    two.set("a", sample={"neg": "oldtrigger, blurry hill"})
    got = two.compare()
    assert settings(got) == [{"setting": "neg", "prompt": None, "value": "differs"}]


def test_other_options_in_a_prompt_are_compared(two):
    two.prompts("b", f"{WITH} --hill 5", WITHOUT)
    entry = {"setting": "prompt_options", "prompt": 0, "value": "differs"}
    assert settings(two.compare()) == [entry]


# -- the order in which the trainer reads a prompt


@pytest.mark.parametrize("triggers", [("7", "8"), ("7", "oldtrigger")])
def test_a_trigger_in_an_option_is_not_taken_for_the_trigger(two, triggers):
    for key, trigger in zip(("a", "b"), triggers, strict=True):
        two.set(key, trigger_word=trigger)
        two.prompts(key, f"{WITH} --d {'7' if key == 'a' else '8'}", WITHOUT)
    got = two.compare()
    assert settings(got) == [
        {"setting": "seed", "prompt": 0, "job": 7, "compare_to": 8}
    ]


def test_a_numeric_trigger_leaves_equal_options_equal(two):
    two.set("a", trigger_word="7")
    for key in ("a", "b"):
        two.prompts(key, f"{WITH} --d 7", WITHOUT)
    got = two.compare()
    assert len(got["matched"]["prompts"]) == 2 and settings(got) == []


def test_a_placeholder_in_an_option_is_filled_in(two):
    two.set("a", trigger_word="7")
    two.set("b", trigger_word="8")
    for key in ("a", "b"):
        two.prompts(key, f"{WITH} --d [trigger]", WITHOUT)
    entry = {"setting": "seed", "prompt": 0, "job": 7, "compare_to": 8}
    assert settings(two.compare()) == [entry]


def test_the_triggers_in_a_negative_option_are_different_words(two):
    two.set("a", trigger_word="zetxil")
    for key in ("a", "b"):
        two.prompts(key, f"{WITH} --n [trigger]", WITHOUT)
    entry = {"setting": "neg", "prompt": 0, "value": "differs"}
    assert settings(two.compare()) == [entry]


def test_the_trainer_does_not_fill_in_the_trigger_in_the_field_neg(two):
    two.set("a", sample={"neg": "[trigger]"})
    two.set("b", sample={"neg": "oldtrigger"})
    got = two.compare()
    assert settings(got) == [{"setting": "neg", "prompt": None, "value": "differs"}]
    assert got["recipe_differences"] == [{"setting": "sample.neg", "value": "differs"}]


# -- conditioning pictures


def conditioning(got: dict) -> list[int]:
    found = got["matched"]["unmatched"]
    assert all(entry["reason"] == matching.OTHER_CONDITION for entry in found)
    return [entry["prompt"] for entry in found]


@pytest.mark.parametrize("name", ["ctrl_img", "ctrl_img_1", "ctrl_img_2", "ctrl_img_3"])
def test_a_prompt_with_another_control_picture_is_not_paired(two, name):
    for key in ("a", "b"):
        two.prompts(key, {"prompt": WITH, name: f"/invented/{key}.png"}, WITHOUT)
    got = two.compare()
    assert conditioning(got) == [0] and settings(got) == []
    assert [p["prompt"] for p in got["paired"]] == [1]


def test_a_control_picture_in_the_text_counts(two):
    two.prompts("a", f"{WITH} --ctrl_img /invented/a.png", WITHOUT)
    got = two.compare()
    assert conditioning(got) == [0] and settings(got) == []


def test_the_same_control_picture_said_in_another_way_is_paired(two):
    place = "/invented/a.png"
    two.prompts("a", {"prompt": WITH, "ctrl_img": place}, WITHOUT)
    item = {"prompt": WITH, "ctrl_img": place, "ctrl_img_1": place, "ctrl_idx": 0}
    two.prompts("b", item, WITHOUT)
    got = two.compare()
    assert conditioning(got) == [] and settings(got) == []


def test_test_pictures_go_to_the_prompts_in_turn(two):
    two.set("a", adapter={"test_img_path": "/invented/1.png, /invented/2.png,"})
    two.set("b", adapter={"test_img_path": ["/invented/1.png", "/invented/3.png"]})
    for key in ("a", "b"):
        two.prompts(key, WITH, WITHOUT, "a boat")
    got = two.compare()
    assert conditioning(got) == [1]
    assert [p["prompt"] for p in got["matched"]["prompts"]] == [0, 2]


@pytest.mark.parametrize("value", [[], "", 5, [5], [""], {"a": 1}])
def test_test_pictures_that_cannot_be_read_never_match(two, value):
    for key in ("a", "b"):
        two.set(key, adapter={"test_img_path": value})
    got = two.compare()
    assert conditioning(got) == [0, 1] and result(got) == "unmatched"


@pytest.mark.parametrize("value", ["", 5, "bad\0name"])
def test_a_control_picture_that_cannot_be_read_never_matches(two, value):
    for key in ("a", "b"):
        two.prompts(key, {"prompt": WITH, "ctrl_img": value}, WITHOUT)
    assert conditioning(two.compare()) == [0]


# -- the job's name in a path


def test_the_jobs_name_in_a_control_picture_is_filled_in(two):
    item = {"prompt": WITH, "ctrl_img": "/invented/[name].png"}
    for key in ("a", "b"):
        two.prompts(key, item, WITHOUT)
        two.set(key, adapter={"test_img_path": "/invented/same.png"})
    assert conditioning(two.compare()) == [0]
    two.prompts("b", {"prompt": WITH, "ctrl_img": "/invented/firstrun.png"}, WITHOUT)
    assert conditioning(two.compare()) == []


def test_the_jobs_name_in_a_test_picture_is_filled_in(two):
    for key in ("a", "b"):
        two.set(key, adapter={"test_img_path": "/invented/[name].png"})
    assert conditioning(two.compare()) == [0, 1]


def test_the_jobs_name_in_a_dataset_folder_is_filled_in(two):
    for name in ("firstrun", "secondrun"):
        two.lab.dataset(name, {"p1": None})
    for key in ("a", "b"):
        folder = str(two.lab.datasets / "[name]")
        two.set(key, datasets=[{"folder_path": folder}])
    got = two.compare()
    assert got["jobs"]["dataset"] == "different_folders"
    references = [r["path"] for r in two.request["references"]]
    assert references and all("/firstrun/" in path for path in references)
    # The two texts are equal, the folders are not.
    entry = {"setting": "datasets.folder_path", "value": "differs"}
    assert got["recipe_differences"] == [entry]
    folder = str(two.lab.datasets / "firstrun")
    two.set("b", datasets=[{"folder_path": folder}])
    assert two.compare()["jobs"]["dataset"] == "same_folder"


# -- the recipe


def test_one_recorded_difference_is_said_and_is_no_proven_cause(two):
    two.set("b", train={"lr": 0.0002})
    two.score("a", {"1000_0": 0.7})
    got = two.compare()
    assert got["recipe_differences"] == [
        {"setting": "train.lr", "job": 0.0001, "compare_to": 0.0002}
    ]
    assert got["verdict"]["one_recorded_difference"] is True
    assert "not a proven cause" in got["verdict"]["detail"]
    two.set("b", network={"linear": 16})
    got = two.compare()
    assert got["verdict"]["one_recorded_difference"] is False
    assert "proven cause" not in got["verdict"]["detail"]


def test_one_difference_with_other_sample_settings_is_not_called_one(two):
    two.set("b", sample={"seed": 43})
    got = two.compare()
    assert len(got["recipe_differences"]) == 1
    assert got["verdict"]["one_recorded_difference"] is False


def test_only_numbers_switches_and_fixed_choices_are_shown(two):
    two.set("a", train={"optimizer": "adamw8bit", "do_cfg": True, "lr": float("nan")})
    two.set("b", train={"optimizer": "prodigy", "do_cfg": False})
    two.set("a", train={"diff_output_preservation_class": "zetxil"})
    two.set("a", model={"name_or_path": "/invented/place"}, odd={"note": "zetxil"})
    two.set("b", datasets=[{"folder_path": "/invented/b", "resolution": [512]}])
    two.set("a", train={"zetxil on a hill": 5})
    found = two.compare()["recipe_differences"]
    assert sorted(found, key=lambda d: d["setting"]) == [
        {"setting": "datasets.folder_path", "value": "differs"},
        {"setting": "datasets.resolution", "job": "not set", "compare_to": [512]},
        {"setting": "model.name_or_path", "value": "differs"},
        {"setting": "other settings", "value": "differs", "count": 2},
        {"setting": "train.diff_output_preservation_class", "value": "differs"},
        {"setting": "train.do_cfg", "job": True, "compare_to": False},
        {"setting": "train.lr", "value": "differs"},
        {"setting": "train.optimizer", "job": "adamw8bit", "compare_to": "prodigy"},
    ]


def test_words_that_are_no_known_choice_are_not_shown(two):
    two.set("a", train={"optimizer": "Zetxil", "timestep_type": "zetxil"})
    two.set("a", model={"arch": "zetxil"}, trigger_word=7)
    two.set("b", trigger_word=8)
    two.set("a", datasets=[{"folder_path": "/invented", "caption_ext": "zetxil"}])
    got = two.compare(references=two.dataset)
    assert "zetxil" not in json.dumps(got).lower()
    assert got["jobs"]["job"]["family"] is None
    assert got["jobs"]["compare_to"]["family"] == "flex1"
    found = {d["setting"]: d for d in got["recipe_differences"]}
    names = ("train.optimizer", "train.timestep_type", "datasets.caption_ext")
    for name in (*names, "model.arch", "trigger_word"):
        assert found[name] == {"setting": name, "value": "differs"}


def test_known_choices_are_shown(two):
    two.set("a", model={"arch": "krea2"}, network={"type": "lokr"})
    two.set("b", network={"type": "lora"})
    found = two.compare()["recipe_differences"]
    assert {"setting": "model.arch", "job": "krea2", "compare_to": "flex1"} in found
    assert {"setting": "network.type", "job": "lokr", "compare_to": "lora"} in found


def test_the_names_of_unknown_settings_are_not_shown(two):
    # A known name in another place, and below a known setting, is unknown too.
    two.set("a", zetxil=1, optimizer="adamw8bit", train={"lr": {"zetxil": 1}})
    got = two.compare()
    assert "zetxil" not in json.dumps(got)
    other = {"setting": "other settings", "value": "differs", "count": 3}
    assert got["recipe_differences"] == [
        {"setting": "train.lr", "job": "not set", "compare_to": 0.0001},
        other,
    ]


def test_several_unknown_settings_are_not_one_difference(two):
    two.set("a", odd=1)
    assert two.compare()["verdict"]["one_recorded_difference"] is True
    two.set("a", odder=1)
    got = two.compare()
    assert len(got["recipe_differences"]) == 1
    assert got["verdict"]["one_recorded_difference"] is False


def test_every_setting_of_the_form_is_known():
    process = default_job_config()["config"]["process"][0]
    process["sample"]["samples"] = [{"prompt": "x", "seed": 1, "ctrl_img": "y"}]
    paths = [
        path for path in matching.flat(process) if path[0] not in matching.IDENTITY
    ]
    assert [path for path in paths if not known.setting(path)] == []


def test_without_the_list_of_models_no_family_is_shown(two):
    two.lab.fake.archs = []
    two.set("b", model={"arch": "krea2"})
    got = two.compare()
    assert got["jobs"]["job"]["family"] is None
    assert compare.OTHER_FAMILY in got["caveats"]
    entry = {"setting": "model.arch", "value": "differs"}
    assert got["recipe_differences"] == [entry]


def test_each_difference_inside_several_datasets_counts(two):
    folder = str(two.lab.datasets / "firstset")
    one, more = {"folder_path": folder}, {"folder_path": folder, "num_repeats": 2}
    two.set("a", datasets=[one, one])
    two.set("b", datasets=[more, more])
    got = two.compare(references=two.dataset)
    assert [d["setting"] for d in got["recipe_differences"]] == [
        "datasets.0.num_repeats",
        "datasets.1.num_repeats",
    ]


def test_what_names_a_job_is_no_difference_of_the_recipe(two):
    two.set("a", name="firstrun", log_dir="/invented/log", logging={"run_name": "x"})
    assert two.compare()["recipe_differences"] == []


# -- the datasets


def test_both_jobs_are_measured_against_the_dataset_of_the_first(two):
    folder = str(two.lab.datasets / "secondset")
    two.set("b", datasets=[{"folder_path": folder}])
    got = two.compare()
    assert len(two.request["references"]) == 2 and len(two.request["images"]) == 8
    assert got["references"]["dataset"] == "of job"
    assert got["jobs"]["dataset"] == "different_folders"
    assert compare.OTHER_FOLDER in got["caveats"]
    got = two.compare(job=two.other, compare_to=two.job)
    assert len(two.request["references"]) == 1


def test_a_dataset_can_be_given_for_both(two):
    got = two.compare(references=two.other_dataset)
    assert got["references"]["dataset"] == two.other_dataset
    assert got["references"]["used"] == 1
    assert got["jobs"]["dataset"] == "same_folder"


def test_datasets_that_cannot_be_read_are_unknown(two):
    two.set("b", datasets=[])
    assert two.compare()["jobs"]["dataset"] == "unknown"
    two.set("a", datasets=[{"folder_path": "bad\0name"}])
    assert two.compare(references=two.dataset)["jobs"]["dataset"] == "unknown"
    with pytest.raises(Problem, match="list_datasets"):
        two.compare()


# -- scores that are missing


def test_a_side_without_a_face_is_no_pair(two):
    two.score("a", {"500_0": None, "1000_0": None, "1000_1": 0.1})
    two.score("b", {"500_0": 0.6, "1000_0": 0.6, "1000_1": 0.1})
    got = two.compare()
    last = got["summary"]["last"]
    assert last["triggered"] == {
        "pairs": 0,
        "without_score": 1,
        "mean_difference": None,
        "wins": {"job": 0, "compare_to": 0, "even": 0},
    }
    assert last["separation_difference"] is None and got["summary"]["best"] is None
    assert got["paired"][0]["differences"][0] == {"step": 500, "difference": None}
    assert got["jobs"]["job"]["best_step"] is None
    assert got["jobs"]["compare_to"]["best_step"] == 500
    assert any("match line" in text for text in got["caveats"])


def test_no_pair_with_two_faces_is_not_called_equal(two):
    two.score("a", {f"{s}_{p}": None for s in (500, 1000) for p in (0, 1)})
    got = two.compare()
    assert result(got) == "not_scored" and "face" in got["verdict"]["detail"]


def test_without_the_set_up_the_configs_are_still_compared(two, monkeypatch):
    monkeypatch.delenv("ATK_SCORE_PYTHON")
    two.set("b", train={"lr": 0.0002})
    got = two.compare()
    assert got["scored"] is False and result(got) == "not_scored"
    assert "ATK_SCORE_PYTHON" in got["verdict"]["detail"]
    assert len(got["matched"]["prompts"]) == 2 and len(got["recipe_differences"]) == 1
    assert got["scores"] is None and got["summary"] is None and got["paired"] == []
    assert not (two.source / "seen.json").exists()


def test_a_picture_that_cannot_be_read_is_reported_for_its_job(two):
    two.score("b", {"500_0": "unreadable"})
    got = two.compare()
    assert got["jobs"]["job"]["problems"] == []
    assert "1 sample file" in " ".join(got["jobs"]["compare_to"]["problems"])
    assert [d["step"] for d in got["paired"][0]["differences"]] == [1000]


def test_the_job_without_samples_is_named(two):
    two.sampled("b")
    with pytest.raises(Problem, match="^compare_to: There are no still pictures"):
        two.compare()


# -- which steps


def test_jobs_with_other_steps_are_compared_last_against_last(two):
    two.sampled("b", 500, 750)
    got = two.compare()
    last = got["summary"]["last"]
    assert (last["job_step"], last["compare_to_step"]) == (1000, 750)
    assert [d["step"] for d in got["paired"][0]["differences"]] == [500]
    assert compare.OTHER_LAST in got["caveats"]


def test_more_pictures_than_the_limit_keep_the_same_steps(two, monkeypatch):
    monkeypatch.setattr(scoring, "SAMPLE_LIMIT", 10)
    two.sampled("a", *range(0, 2001, 100))
    two.sampled("b", *range(0, 1501, 50))
    got = two.compare()
    first, second = (
        [r["step"] for r in got["scores"][s]] for s in ("job", "compare_to")
    )
    assert len(first) <= 5 and len(second) <= 5
    assert first[-1] == 2000 and second[-1] == 1500
    assert set(first) - {2000} <= set(second) and len(set(first) & set(second)) == 4
    left = got["jobs"]["job"]["steps_left_out"]
    assert sorted(first + left) == list(range(0, 2001, 100))


@pytest.mark.parametrize("counts", [(61, 61), (200, 3)])
def test_never_more_than_120_pictures_of_a_job(two, counts):
    for key, count in zip(("a", "b"), counts, strict=True):
        two.sampled(key, *range(0, count * 10, 10))
    two.compare()
    names = [image["path"].split("/")[-3] for image in two.request["images"]]
    assert 0 < names.count("firstrun") <= 120 and 0 < names.count("secondrun") <= 120


def test_steps_that_only_one_job_has_fill_the_room():
    shared = {s: {0: None} for s in (0, 100)}
    first = shared | {s: {0: None} for s in range(1, 500, 7)}
    chosen = compare.fitting_both(first, shared | {50: {0: None}}, 10)
    assert {0, 100} <= set(chosen[0]) and len(chosen[0]) == 10
    assert chosen[1] == [0, 50, 100]


def test_a_step_that_is_too_large_alone_is_refused(two, monkeypatch):
    monkeypatch.setattr(scoring, "SAMPLE_LIMIT", 1)
    with pytest.raises(Problem, match="at most 1 "):
        two.compare()


def test_a_step_below_the_match_line_is_never_the_best(two):
    two.score("a", {"500_0": 0.41, "1000_0": 0.3})
    two.score("b", {"500_0": 0.42, "1000_0": 0.3})
    jobs = two.compare()["jobs"]
    assert jobs["job"]["best_step"] is None and jobs["compare_to"]["best_step"] == 500


# -- the two jobs


def test_the_same_job_twice_is_refused(two):
    with pytest.raises(Problem, match="two different jobs"):
        two.compare(compare_to=two.job)


def test_two_model_families_are_compared_with_a_caveat(two):
    assert compare.OTHER_FAMILY not in two.compare()["caveats"]
    two.set("b", model={"arch": "krea2"})
    got = two.compare()
    assert got["jobs"]["compare_to"]["family"] == "krea2"
    assert compare.OTHER_FAMILY in got["caveats"] and got["paired"]


def test_a_job_that_is_not_finished_is_said(two):
    two.lab.set("b", status="stopped")
    got = two.compare()
    assert got["jobs"]["compare_to"]["state"] == "stopped"
    assert compare.NOT_FINISHED in got["caveats"]


# -- the last steps of a job that has not finished


def unfinished(two, *steps, state="running"):
    """The second job is not at its end; its samples are those of these steps."""
    two.lab.set("b", status=state)
    two.sampled("b", *steps)


def test_the_last_step_of_an_unfinished_job_names_no_winner(two):
    unfinished(two, 0)
    two.sampled("a", 0, 1000)
    two.score("a", {"0_0": 0.2, "0_1": 0.1, "1000_0": 0.7, "1000_1": 0.1})
    two.score("b", {"0_0": 0.2, "0_1": 0.1})
    got = two.compare()
    assert result(got) == "no_clear_difference" and "better" not in got["verdict"]
    assert "not finished" in got["verdict"]["detail"]
    last = got["summary"]["last"]
    assert last["comparable"] is False and last["reason"] == compare.LAST_LEFT_OUT
    assert last["triggered"]["mean_difference"] == 50.0


@pytest.mark.parametrize("swapped", [False, True])
def test_same_steps_still_decide_for_an_unfinished_job(two, swapped):
    unfinished(two, 500)
    two.score("a", {"500_0": 0.3, "500_1": 0.1, "1000_0": 0.7})
    two.score("b", {"500_0": 0.2, "500_1": 0.1})
    jobs = {"job": two.other, "compare_to": two.job} if swapped else {}
    got = two.compare(**jobs)
    assert result(got) == "observed_difference"
    assert set(got["verdict"]["better"]) == {"same_steps"}
    assert "not finished" in got["verdict"]["detail"]


def test_best_steps_still_decide_for_an_unfinished_job(two):
    unfinished(two, 750)
    two.score("a", {"500_0": 0.8, "1000_0": 0.7})
    two.score("b", {"750_0": 0.6})
    better = two.compare()["verdict"]["better"]
    assert better == {"best": {"job": ["likeness", "separation"], "compare_to": []}}


def test_an_unfinished_job_at_the_same_last_step_is_compared(two):
    unfinished(two, 500, 1000, state="stopped")
    two.score("a", {"1000_0": 0.7})
    two.score("b", {"1000_0": 0.5})
    got = two.compare()
    assert got["summary"]["last"]["comparable"] is True
    assert got["verdict"]["better"]["last"]["job"] == ["likeness", "separation"]
    assert "not finished" not in got["verdict"]["detail"]


def test_two_finished_jobs_of_other_lengths_are_compared_at_the_end(two):
    unfinished(two, 750, state="completed")
    two.score("a", {"1000_0": 0.7})
    two.score("b", {"750_0": 0.3})
    got = two.compare()
    assert got["summary"]["last"]["comparable"] is True
    assert got["verdict"]["better"]["last"]["job"] == ["likeness", "separation"]


def test_nothing_left_to_compare_with_an_unfinished_job(two):
    unfinished(two, 250)
    two.score("a", {"1000_0": 0.7})
    two.score("b", {"250_0": 0.2})
    got = two.compare()
    assert result(got) == "no_clear_difference"
    assert got["verdict"]["detail"].startswith(compare.NOTHING_LEFT)
    assert "not finished" in got["verdict"]["detail"]


def test_an_unfinished_job_without_any_face_is_not_scored(two):
    unfinished(two, 250)
    two.score("b", {"250_0": None, "250_1": None})
    assert result(two.compare()) == "not_scored"


def test_the_usual_caveats(two):
    text = " ".join(two.compare()["caveats"])
    for part in ("one seed per prompt", "training pictures", "few", "captions"):
        assert part in text


# -- as a tool


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_the_tool_checks_its_arguments(two):
    two.compare()
    assert server.TOOLS["compare_jobs"].read_only
    async with McpClient(server.build(two.lab.workbench)) as client:
        good = {"job": two.job, "compare_to": two.other}
        result = await client.call_tool("compare_jobs", good)
        assert not result.is_error
        assert result.structured_content["scored"] is True
        bads = ({"job": "firstrun"}, {"compare_to": None}, {"references": "firstset"})
        for bad in (*bads, {"steps": [500]}):
            result = await client.call_tool("compare_jobs", good | bad)
            assert result.is_error, bad
            assert "Invalid tool arguments" in result.content[0].text
