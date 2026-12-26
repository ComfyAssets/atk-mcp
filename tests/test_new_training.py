"""plan_new_training: the config it builds, what it refuses and what it says."""

import json
import time

import pytest

from atk_mcp.client import Problem


def stored_process(lab, got) -> dict:
    return lab.stored(got["plan_id"])["config"]["config"]["process"][0]


# -- the starting point


def test_exactly_one_starting_point(lab):
    for args in ({}, {"from_job": lab.done_job, "model": "krea2"}):
        with pytest.raises(Problem, match="from_job or model"):
            lab.plan_new(**args)


def test_an_old_job_gives_its_recipe_not_its_person(lab):
    got = lab.plan_new(from_job=lab.done_job, trigger="zetxil")
    process = lab.stored(got["plan_id"])["config"]["config"]["process"][0]
    assert process["train"]["lr"] == 1e-4 and process["trigger_word"] == "zetxil"
    assert "oldtrigger" not in json.dumps(process)
    assert got["dropped"] == ["datasets", "trigger_word", "sample.samples"]


def test_the_dataset_changes_and_its_technical_settings_stay(lab):
    lab.configure(
        "j1",
        datasets=[
            {
                "folder_path": "/invented/pictures",
                "default_caption": "oldtrigger smiling",
                "resolution": [512, 768],
                "caption_dropout_rate": 0.1,
            }
        ],
    )
    process = stored_process(lab, lab.plan_new(from_job=lab.done_job))
    assert process["datasets"] == [
        {
            "folder_path": str(lab.datasets / "mabel"),
            "resolution": [512, 768],
            "caption_dropout_rate": 0.1,
        }
    ]


def test_traces_of_the_old_job_are_dropped_and_named(lab):
    lab.configure(
        "j1",
        name="oldtrigger",
        log_dir="/invented/logs",
        first_sample={"samples": [{"prompt": "oldtrigger"}]},
        logging={"log_every": 1, "use_wandb": True, "run_name": "oldtrigger"},
        save={"hf_repo_id": "someone/oldtrigger", "push_to_hub": True},
        train={
            "start_step": 500,
            "diff_output_preservation_class": "oldtrigger dog",
            "negative_prompt": "the old person",
            "unconditional_prompt": "the old person",
        },
        sample={"neg": "the old person", "prompts": ["oldtrigger"]},
    )
    got = lab.plan_new(from_job=lab.done_job)
    process = stored_process(lab, got)
    assert "oldtrigger" not in json.dumps(process).lower()
    assert "the old person" not in json.dumps(process)
    assert process["save"]["push_to_hub"] is False
    assert process["logging"] == {"log_every": 1}
    assert set(got["dropped"][3:]) == {
        *("name", "log_dir", "first_sample", "logging.use_wandb", "logging.run_name"),
        *("save.hf_repo_id", "train.start_step", "sample.neg"),
        "train.diff_output_preservation_class",
        "train.negative_prompt",
        "train.unconditional_prompt",
    }


def test_dropped_words_can_be_given_again(lab):
    old = {"negative_prompt": "old", "unconditional_prompt": "old"}
    lab.configure("j1", train=old, sample={"neg": "old"})
    new = {
        "train.negative_prompt": "blurry",
        "train.unconditional_prompt": "a picture",
        "sample.neg": "blurry",
    }
    process = stored_process(lab, lab.plan_new(from_job=lab.done_job, changes=new))
    assert process["train"]["negative_prompt"] == process["sample"]["neg"] == "blurry"
    assert process["train"]["unconditional_prompt"] == "a picture"


@pytest.mark.parametrize(
    "parts",
    [
        {"datasets": [{"folder_path": "/a"}, {"folder_path": "/b"}]},
        {"datasets": []},
        {"datasets": [{"folder_path": "/a", "control_path": "/c"}]},
        {"datasets": [{"folder_path": "/a", "control_path_2": "/c"}]},
        {"datasets": [{"folder_path": "/a", "mask_path": "/m"}]},
        {"sample": {"samples": [{"prompt": "x", "ctrl_img": "/c.png"}]}},
        {"network": {"pretrained_lora_path": "/x.safetensors"}},
        {"model": {"lora_path": "/x.safetensors"}},
        {"adapter": {"type": "ip"}},
        {"type": "concept_slider"},
        {"network": None},  # the trainer would train the whole model
        {"train": {"steps": None}},
        {"save": {"save_every": 0}},
    ],
)
def test_an_old_job_that_cannot_be_copied_is_refused(lab, parts):
    lab.configure("j1", **parts)
    with pytest.raises(Problem):
        lab.plan_new(from_job=lab.done_job)


def test_a_job_that_is_no_training_is_refused(lab):
    lab.set("j1", job_type="caption")
    with pytest.raises(Problem, match="not a training"):
        lab.plan_new(from_job=lab.done_job)


def test_an_old_format_is_brought_up_to_date_as_the_form_does(lab):
    lab.configure("j1", type="ui_trainer", model={"auto_memory": True})
    process = stored_process(lab, lab.plan_new(from_job=lab.done_job))
    assert process["type"] == "diffusion_trainer"
    assert process["model"]["layer_offloading"] is True
    assert "auto_memory" not in process["model"]
    assert process["logging"] == {"log_every": 1, "use_ui_logger": True}


def test_a_preset_starts_from_the_forms_defaults(lab):
    got = lab.plan_new(model="krea2")
    process = stored_process(lab, got)
    assert process["model"]["arch"] == "krea2" and process["train"]["steps"] == 3000
    assert process["datasets"][0]["cache_latents_to_disk"] is True
    assert process["datasets"][0]["folder_path"] == str(lab.datasets / "mabel")
    assert got["dropped"] == []


def test_a_preset_with_unreadable_values_is_refused(lab):
    with pytest.raises(Problem, match="Set up one job"):
        lab.plan_new(model="odd_model")


def test_only_image_presets_are_accepted(lab):
    with pytest.raises(Problem, match="image"):
        lab.plan_new(model="clip_model")
    with pytest.raises(Problem, match="list_models"):
        lab.plan_new(model="nothing")


# -- the config


def test_the_plan_holds_everything_the_job_needs(lab):
    got = lab.plan_new(name="fresh", from_job=lab.done_job, prompts=["one", "two"])
    body = lab.stored(got["plan_id"])
    assert set(body) == {"operation", "name", "gpu_ids", "config", "binding"}
    assert (body["operation"], body["name"], body["gpu_ids"]) == (
        "create",
        "fresh",
        "0",
    )
    config, process = body["config"], stored_process(lab, got)
    assert config["job"] == "extension" and config["config"]["name"] == "fresh"
    assert process["training_folder"] == str(lab.training)
    assert process["sample"]["samples"] == [{"prompt": "one"}, {"prompt": "two"}]
    assert process["train"]["skip_first_sample"] is False


def test_every_checkpoint_is_kept(lab):
    got = lab.plan_new(from_job=lab.done_job, steps=3000)  # a save every 250
    assert got["settings"]["save.max_step_saves_to_keep"] == 13
    [note] = got["notes"]
    assert "max_step_saves_to_keep" in note and "every scheduled checkpoint" in note


def test_changes_are_applied_and_shown(lab):
    changes = {"train.lr": 1, "datasets.resolution": [1024], "network.linear": 16}
    got = lab.plan_new(from_job=lab.done_job, changes=changes)
    process = stored_process(lab, got)
    assert process["train"]["lr"] == 1 and process["network"]["linear"] == 16
    assert process["datasets"][0]["resolution"] == [1024]
    assert changes.items() <= got["settings"].items()


def test_the_saves_follow_a_changed_interval(lab):
    got = lab.plan_new(from_job=lab.done_job, changes={"save.save_every": 300})
    assert got["settings"]["save.max_step_saves_to_keep"] == 5  # 1000 / 300, rounded up


def test_a_fraction_may_replace_a_whole_number_only_where_it_makes_sense(lab):
    # JavaScript writes 1.0 as 1, so a stored job cannot tell them apart.
    lab.configure("j1", sample={"guidance_scale": 4})
    got = lab.plan_new(from_job=lab.done_job, changes={"sample.guidance_scale": 3.5})
    assert got["settings"]["sample.guidance_scale"] == 3.5


@pytest.mark.parametrize("path", [
    "training_folder", "sqlite_db_path", "device", "type",
    "save.push_to_hub", "model.name_or_path", "train.no_such_setting",
    "", ".", "train", "datasets", "datasets.folder_path", "trigger_word", "sample.samples",
    "model.arch", "train.lr.x", "sample.samples.prompt", "network.type.0",
])  # fmt: skip
def test_protected_and_unknown_settings_are_refused(lab, path):
    with pytest.raises(Problem):
        lab.plan_new(from_job=lab.done_job, changes={path: "x"})


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("train.steps", 1.5),
        ("train.steps", True),
        ("train.steps", "900"),
        ("train.steps", 0),
        ("train.lr", float("nan")),
        ("train.lr", "1e-4"),
        ("train.optimizer", 3),
        ("train.optimizer", "../../x"),
        ("train.optimizer", "a\nb"),
        ("datasets.resolution", 512),
        ("datasets.resolution", []),
        ("datasets.resolution", [True]),
        ("save.max_step_saves_to_keep", 1),
        ("save.save_every", 0),
    ],
)
def test_a_value_must_fit_its_setting(lab, path, value):
    with pytest.raises(Problem):
        lab.plan_new(from_job=lab.done_job, changes={path: value})


def test_steps_are_given_once(lab):
    with pytest.raises(Problem, match="once"):
        lab.plan_new(from_job=lab.done_job, steps=500, changes={"train.steps": 600})
    with pytest.raises(Problem, match="steps"):
        lab.plan_new(from_job=lab.done_job, steps=0)


@pytest.mark.parametrize(
    "args",
    [
        {"name": ""},
        {"name": "../up"},
        {"name": ".hidden"},
        {"name": "a b"},
        {"name": "a\n"},
        {"name": "a" * 101},
        {"trigger": " "},
        {"trigger": " zetxil"},
        {"prompts": []},
        {"prompts": ["one", " "]},
        {"gpu_ids": "all"},
    ],
)
def test_bad_words_are_refused(lab, args):
    with pytest.raises(Problem):
        lab.plan_new(from_job=lab.done_job, **args)


# -- the output folder


def test_a_leftover_folder_is_refused(lab):
    (lab.training / "mabel-v2").mkdir()
    with pytest.raises(Problem, match="would continue"):
        lab.plan_new(name="mabel-v2", from_job=lab.done_job)


def test_a_name_that_a_job_has_is_refused(lab):
    lab.job("j2", "taken")  # it never ran, so it has no folder
    with pytest.raises(Problem, match="already has a job"):
        lab.plan_new(name="taken", from_job=lab.done_job)


def test_a_relative_training_folder_is_refused(lab):
    lab.fake.settings["TRAINING_FOLDER"] = "output"
    with pytest.raises(Problem, match="relative"):
        lab.plan_new(from_job=lab.done_job)


# -- what the plan says


def test_planning_sends_nothing_that_acts(lab):
    lab.plan_new(from_job=lab.done_job)
    assert lab.fake.acts == []


def test_a_plan_lasts_15_minutes_and_names_its_grant(lab, monkeypatch):
    got = lab.plan_new(from_job=lab.done_job)
    assert 890 < got["expires_unix"] - time.time() <= 900
    assert (got["needs_grant"], got["granted"]) == ("train_create", False)
    monkeypatch.setenv("ATK_ENABLE", "train_create")
    assert lab.plan_new(from_job=lab.done_job)["granted"] is True


def test_no_text_or_path_of_the_caller_comes_back(lab):
    prompts = ["zetxil on a hill", "a red kite", "[trigger] at sea"]
    got = lab.plan_new(from_job=lab.done_job, prompts=prompts)
    text = json.dumps(got)
    assert got["prompts"] == {"count": 3, "with_trigger": [True, False, True]}
    for private in ("zetxil", "kite", "garden", str(lab.root), "invented"):
        assert private not in text


def test_free_text_settings_come_back_as_their_length(lab):
    lab.configure(
        "j1",
        train={"diff_output_preservation_class": "person", "negative_prompt": ""},
        sample={"neg": ""},
    )
    changes = {
        "sample.neg": "blurry",
        "train.negative_prompt": "grainy",
        "train.diff_output_preservation_class": "sailor",
    }
    got = lab.plan_new(from_job=lab.done_job, changes=changes)
    for path, value in changes.items():
        assert got["settings"][path] == {"text_length": 6}
        assert value not in json.dumps(got)


PLACEHOLDER = "${INVENTED_NAME}"


@pytest.mark.parametrize(
    "args",
    [
        {"trigger": PLACEHOLDER},
        {"prompts": [f"a {PLACEHOLDER} b"]},
        {"prompts": ["an open ${INVENTED_NAME"]},  # a later brace of the file closes it
        {"changes": {"train.optimizer": PLACEHOLDER}},
    ],
)
def test_a_placeholder_for_the_environment_is_refused(lab, args):
    with pytest.raises(Problem, match="environment") as caught:
        lab.plan_new(from_job=lab.done_job, **args)
    assert "INVENTED" not in str(caught.value)


@pytest.mark.parametrize(
    "parts",
    [
        {"model": {"vae_path": PLACEHOLDER}},
        {"network": {"network_kwargs": {PLACEHOLDER: [1]}}},
    ],
)
def test_a_placeholder_in_an_old_job_is_refused(lab, parts):
    lab.configure("j1", **parts)
    with pytest.raises(Problem, match="environment"):
        lab.plan_new(from_job=lab.done_job)


def test_a_placeholder_in_a_dataset_name_is_refused(lab):
    named = lab.dataset(PLACEHOLDER, {"a": "zetxil"})
    with pytest.raises(Problem, match="environment"):
        lab.plan_new(from_job=lab.done_job, dataset=named)


def test_other_dollar_signs_are_fine(lab):
    assert lab.plan_new(from_job=lab.done_job, prompts=["$5 {a} ${}", "$ {b}"])


def test_the_trainers_sampling_defaults_are_written_down(lab):
    got = lab.plan_new(from_job=lab.done_job)  # its config has no schedule
    sample = stored_process(lab, got)["sample"]
    assert (sample["sample_every"], sample["sample_start_step"]) == (100, 0)
    assert got["expected"]["samples"] == 2 * 11  # 0, 100, ..., 900 and the end


def test_an_empty_sampling_schedule(lab):
    lab.configure("j1", sample={"sample_every": None, "sample_start_step": None})
    got = lab.plan_new(from_job=lab.done_job)
    sample = stored_process(lab, got)["sample"]
    assert (sample["sample_every"], sample["sample_start_step"]) == (None, 0)
    assert got["expected"]["samples"] == 4  # only the start and the end


@pytest.mark.parametrize(
    ("name", "trigger", "held"),
    [
        ("fresh", "zetxil", False),
        ("zetxil-v2", "zetxil", True),
        ("fresh", "[name]", True),
    ],
)
def test_name_in_a_prompt_is_the_jobs_name(lab, name, trigger, held):
    prompts = ["[name] at sea"]
    got = lab.plan_new(
        name=name, from_job=lab.done_job, trigger=trigger, prompts=prompts
    )
    assert got["prompts"]["with_trigger"] == [held]


def test_name_in_a_caption_is_the_trigger(lab):
    named = lab.dataset("named", {"a": "[name] at sea"})
    got = lab.plan_new(from_job=lab.done_job, dataset=named)
    assert got["dataset"]["captions_with_trigger"] == 1


def test_the_numbers_of_files_to_expect(lab):
    lab.configure("j1", sample={"sample_every": 250})
    got = lab.plan_new(from_job=lab.done_job)  # 1000 steps, 2 prompts
    # 250, 500, 750 and the final file; pictures also at 0.
    assert got["expected"] == {
        "checkpoints": 4,
        "save_steps": {"count": 4, "steps": [250, 500, 750, 1000]},
        "samples": 10,
        "sample_steps": {"count": 5, "steps": [0, 250, 500, 750, 1000]},
    }


def test_long_step_lists_are_cut_and_counted(lab):
    lab.configure("j1", sample={"sample_every": 100})
    expected = lab.plan_new(from_job=lab.done_job, steps=6000)["expected"]
    assert expected["save_steps"]["count"] == expected["checkpoints"] == 24
    assert expected["save_steps"]["steps"] == [n * 250 for n in range(1, 21)]
    assert expected["sample_steps"]["count"] == 61
    assert expected["sample_steps"]["steps"] == [n * 100 for n in range(20)]


@pytest.mark.parametrize("steps", [100, 250])  # the loop ends before its last number
def test_a_run_shorter_than_its_save_interval_warns(lab, steps):
    lab.configure("j1", sample={"sample_every": 50})
    got = lab.plan_new(from_job=lab.done_job, steps=steps)
    [warning] = got["warnings"]
    assert "final file" in warning and "250" in warning
    assert got["expected"]["save_steps"] == {"count": 1, "steps": [steps]}


@pytest.mark.parametrize(
    "sample", [{"sample_every": 1000}, {"sample_every": 250, "sample_start_step": 5000}]
)
def test_a_run_without_samples_in_between_warns(lab, sample):
    lab.configure("j1", sample=sample)
    got = lab.plan_new(from_job=lab.done_job)
    [warning] = got["warnings"]
    assert "first and the last samples" in warning
    assert got["expected"]["sample_steps"] == {"count": 2, "steps": [0, 1000]}


def test_a_run_one_step_longer_than_its_intervals_does_not_warn(lab):
    lab.configure("j1", sample={"sample_every": 250})
    assert lab.plan_new(from_job=lab.done_job, steps=251)["warnings"] == []


def test_the_plan_names_the_dataset_and_the_starting_point(lab):
    got = lab.plan_new(from_job=lab.done_job)
    assert got["starting_point"] == {"job": lab.done_job, "name": "mabel"}
    named = lab.dataset("boats", {"a": "zetxil"})
    got = lab.plan_new(model="krea2", dataset=named)
    assert got["starting_point"] == {"model": "krea2"}
    assert (got["dataset"]["dataset"], got["dataset"]["name"]) == (named, "boats")


def test_a_starting_job_with_a_path_as_its_name_is_named_by_its_handle_only(lab):
    lab.job("j2", "collection/private-run", status="completed")
    handle = lab.workbench.job_handle("j2")
    got = lab.plan_new(from_job=handle)
    assert got["starting_point"] == {"job": handle, "name": None}
    assert "private-run" not in json.dumps(got)


def test_no_samples_are_expected_when_sampling_is_off(lab):
    lab.configure("j1", train={"disable_sampling": True})
    got = lab.plan_new(from_job=lab.done_job)
    assert got["expected"]["samples"] == 0
    assert got["expected"]["sample_steps"] == {"count": 0, "steps": []}
    assert len(got["warnings"]) == 1
    assert any("Sampling is off" in w for w in got["warnings"])


def test_a_good_plan_has_no_warnings(lab):
    assert lab.plan_new(from_job=lab.done_job)["warnings"] == []


def test_caption_problems_are_counted(lab):
    mixed = {"a": "zetxil", "b": "a hill", "c": None, "d": "[trigger] at sea"}
    named = lab.dataset("mixed", mixed)
    got = lab.plan_new(from_job=lab.done_job, dataset=named)
    assert got["dataset"] == {
        "dataset": named,
        "name": "mixed",
        "pictures": 4,
        "other_files": 0,
        "with_caption": 3,
        "without_caption": 1,
        "linked_folders": 0,
        "captions_with_trigger": 2,
    }
    assert [w.split(" ", 1)[0] for w in got["warnings"]] == ["1", "1"]
    assert "without a caption" in got["warnings"][0]
    assert "without the trigger" in got["warnings"][1]
    assert "regularisation" in got["warnings"][1]
    assert "dropout" in got["warnings"][1]


def test_without_a_prompt_that_shows_bleed_the_plan_warns(lab):
    got = lab.plan_new(from_job=lab.done_job, prompts=["zetxil in a garden"])
    assert "bleed" in got["warnings"][0]
    without = lab.plan_new(from_job=lab.done_job, trigger=None, prompts=["a hill"])
    assert (
        without["warnings"] == []
        and without["dataset"]["captions_with_trigger"] is None
    )


def test_preservation_needs_a_trigger(lab):
    lab.configure("j1", train={"diff_output_preservation": True})
    with pytest.raises(Problem, match="trigger"):
        lab.plan_new(from_job=lab.done_job, trigger=None)


def test_a_gated_model_without_a_token_warns(lab):
    assert "token" in lab.plan_new(model="krea2")["warnings"][0]
    lab.configure("j1", model={"arch": "krea2", "name_or_path": "krea/Krea-2-Raw"})
    assert "token" in lab.plan_new(from_job=lab.done_job)["warnings"][0]
    lab.fake.settings["HF_TOKEN"] = "made-up"
    assert not any("token" in w for w in lab.plan_new(model="krea2")["warnings"])


def test_a_preset_warns_about_its_memory_settings(lab):
    lab.fake.settings["HF_TOKEN"] = "made-up"
    [warning] = lab.plan_new(model="krea2")["warnings"]
    assert "default memory settings" in warning and "may not fit this GPU" in warning
    assert "finished job of the same model" in warning
    assert lab.plan_new(from_job=lab.done_job)["warnings"] == []


def test_an_old_job_can_be_planned_without_the_presets(lab):
    lab.fake.archs = []
    assert "gated" in lab.plan_new(from_job=lab.done_job)["warnings"][0]


# -- what the next step can check


def test_the_binding_notices_every_change(lab):
    body = lab.stored(lab.plan_new(name="fresh", from_job=lab.done_job)["plan_id"])
    again = lab.workbench.create_binding
    handle = body["binding"]["dataset"]
    assert again(body["name"], body["config"], handle) == body["binding"]
    assert again("other", body["config"], handle) != body["binding"]
    changed = json.loads(json.dumps(body["config"]))
    changed["config"]["process"][0]["train"]["lr"] = 5
    assert again(body["name"], changed, handle) != body["binding"]
    lab.dataset("mabel", {"extra": "zetxil"})
    assert again(body["name"], body["config"], handle) != body["binding"]
    (lab.training / "fresh").mkdir()
    with pytest.raises(Problem, match="would continue"):
        again(body["name"], body["config"], handle)


@pytest.mark.parametrize(
    ("sample", "samples"),
    [
        ({"sample_every": 250, "sample_start_step": 500}, 8),  # 0, 500, 750, the end
        ({"sample_every": 300, "sample_start_step": None}, 10),
        ({"sample_every": 0}, 4),
        ({"sample_every": 5000}, 4),
    ],
)
def test_the_sample_rounds_follow_the_trainers_loop(lab, sample, samples):
    lab.configure("j1", sample=sample)
    got = lab.plan_new(from_job=lab.done_job)
    assert got["expected"]["samples"] == samples


def test_a_huge_number_of_steps_is_counted_at_once(lab):
    lab.configure("j1", sample={"sample_every": 1})
    got = lab.plan_new(from_job=lab.done_job, steps=10**12)
    assert got["expected"]["samples"] == 2 * (10**12 + 1)
