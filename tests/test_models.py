"""The preset reader and list_models."""

import json

import presets
import pytest

from atk_mcp.client import Problem
from atk_mcp.models import apply_model, parse_model_archs
from atk_mcp.template import default_job_config

PROCESS = "config.process[0]."


def default_process() -> dict:
    return default_job_config()["config"]["process"][0]


def switched(name: str) -> dict:
    process = default_process()
    apply_model(process, parse_model_archs(presets.payload()), name)
    return process


# -- reading


def test_a_preset_is_read_as_literals():
    krea = parse_model_archs(presets.payload())["krea2"]
    assert (krea.label, krea.group, krea.is_video) == ("Krea 2 (raw)", "image", False)
    assert krea.gate_url == "https://huggingface.co/krea/Krea-2-Raw"
    # a constant of the same file counts as a literal
    assert krea.defaults[PROCESS + "model.name_or_path"] == ["krea/Krea-2-Raw", ""]
    assert krea.unreadable == []


def test_values_that_only_code_can_give_are_named():
    odd = parse_model_archs(presets.payload())["odd_model"]
    assert odd.unreadable == [PROCESS + "train.lr", PROCESS + "sample"]


@pytest.mark.parametrize(
    "value",
    ["[1 + 2, 1]", "[RATE * 2, 1]", "[1]", "5", "[{ a: f() }, {}]", "[{ a }, {}]"]
    + [
        "[1_000, 1]",
        "[[...RATES], []]",
        "[on ? 1 : 2, 1]",
        "[`x`, 1]",
        "[new Set(), 1]",
    ],
)
def test_no_unreadable_value_passes_silently(value):
    found = parse_model_archs(presets.one(f'"{PROCESS}train.x": {value}'))["m"]
    assert found.unreadable


@pytest.mark.parametrize("key", ["meta.name", PROCESS + "sample.samples[0].seed"])
def test_a_key_in_an_unknown_place_is_unreadable(key):
    found = parse_model_archs(presets.one(f'"{key}": [1, 2]'))["m"]
    assert found.unreadable == [key]


def test_constants_of_the_module_are_followed():
    found = parse_model_archs(presets.one(f'"{PROCESS}train.x": [RATE, 1]'))["m"]
    assert found.defaults[PROCESS + "train.x"] == [0.5, 1]


MODEL_PATH = presets.MODEL_PATH


@pytest.mark.parametrize(
    "fields",
    [
        "...base",
        f"...base, defaults: {{ {MODEL_PATH} }}",  # base may still bring sections
        "defaults",
        "[KEY]: {}",
        "get defaults() { return {}; }",
        "defaults() {}",
        "defaults: makeDefaults()",
        f"defaults: {{ ...base, {MODEL_PATH} }}",
        "defaults: {}",
        "controls: []",
        'defaults: { "config.process[0].model.name_or_path": ["", ""] }',
        'defaults: { "config.process[0].model.name_or_path": [PATHS.m, ""] }',
        'defaults: { "config.process[0].model.name_or_path": ["a" + B, ""] }',
        f"defaults: {{ {MODEL_PATH} }}, additionalSections: SECTIONS",
    ],
)
def test_a_preset_that_is_not_plain_is_never_planned(lab, fields):
    answer = presets.entry(fields)
    assert parse_model_archs(answer)["m"].unreadable
    lab.fake.archs = answer["modules"]
    listed = {m["model"]: m for m in lab.workbench.list_models()["models"]}
    assert not listed["m"]["can_plan"]
    with pytest.raises(Problem, match="Set up one job"):
        lab.plan_new(model="m")


def test_quoted_keys_are_read(lab):
    lab.fake.archs = presets.entry(f'"defaults": {{ {MODEL_PATH} }}')["modules"]
    listed = {m["model"]: m for m in lab.workbench.list_models()["models"]}
    assert listed["m"]["can_plan"]
    assert lab.plan_new(model="m")["plan_id"]


def test_the_defaults_of_the_next_entry_are_not_borrowed():
    following = f'}}, {{ "name": "n", "label": "N", defaults: {{ {MODEL_PATH} }}'
    found = parse_model_archs(presets.entry(f"isVideoModel: false {following}"))["m"]
    assert found.defaults == {} and found.unreadable


def test_the_list_agrees_when_the_forms_first_model_is_missing(lab):
    lab.fake.archs = presets.payload(presets.HEAD + presets.OTHERS)["modules"]
    assert not any(m["can_plan"] for m in lab.workbench.list_models()["models"])


def test_a_later_module_replaces_a_preset():
    mine = 'const M = [{ name: "krea2", label: "Mine", group: "video" }];'
    code = presets.HEAD + presets.OTHERS
    assert parse_model_archs(presets.payload(code, mine))["krea2"].label == "Mine"


@pytest.mark.parametrize(
    "answer", [None, [], {}, {"modules": None}, {"modules": [None, {"code": 5}]}]
)
def test_an_unknown_answer_gives_no_presets(answer):
    assert parse_model_archs(answer) == {}


# -- applying, as the form's model menu does


def test_a_preset_replaces_the_values_of_the_model_before():
    process = switched("krea2")
    assert process["model"]["arch"] == "krea2"
    assert process["model"]["name_or_path"] == "krea/Krea-2-Raw"
    assert process["model"]["low_vram"] is True
    assert process["train"]["timestep_type"] == "linear"
    assert process["train"]["bypass_guidance_embedding"] is False  # from flex1
    assert process["datasets"][0]["cache_latents_to_disk"] is True


def test_undefined_removes_a_setting():
    process = switched("krea2")
    assert "conv" not in process["network"] and "conv_alpha" not in process["network"]
    assert process["model"]["model_kwargs"] == {"match": True}
    json.dumps(process, allow_nan=False)


def test_layer_offloading_gets_the_forms_values():
    model = switched("krea2")["model"]
    assert model["layer_offloading"] is False
    assert model["layer_offloading_transformer_percent"] == 1.0
    assert "layer_offloading" not in switched("clip_model")["model"]


def test_the_model_already_selected_changes_nothing():
    assert switched("flex1") == default_process()


def test_unreadable_values_stop_a_switch():
    with pytest.raises(Problem, match="Set up one job"):
        switched("odd_model")


def test_without_the_forms_first_model_nothing_can_be_switched():
    archs = parse_model_archs(presets.payload(presets.HEAD + presets.OTHERS))
    with pytest.raises(Problem, match="Set up one job"):
        apply_model(default_process(), archs, "krea2")


def test_each_default_config_is_a_new_one():
    default_job_config()["config"]["process"].clear()
    assert default_process()["train"]["steps"] == 3000


# -- list_models


def test_models_are_listed_with_what_a_plan_can_use(lab):
    models = {m["model"]: m for m in lab.workbench.list_models()["models"]}
    assert list(models) == ["clip_model", "flex1", "krea2", "odd_model"]  # by label
    assert models["krea2"] == {
        "model": "krea2",
        "label": "Krea 2 (raw)",
        "group": "image",
        "gated": True,
        "can_plan": True,
        "unreadable": [],
    }
    assert not models["odd_model"]["can_plan"] and models["odd_model"]["unreadable"]
    assert not models["clip_model"]["can_plan"]


def test_models_of_one_group(lab):
    got = lab.workbench.list_models(group="video")
    assert [m["model"] for m in got["models"]] == ["clip_model"]
    assert got["groups"] == ["image", "video"]
    with pytest.raises(Problem, match="image, video"):
        lab.workbench.list_models(group="none")


def test_a_preset_file_that_failed_is_counted_without_its_text(lab):
    lab.fake.arch_errors = [{"id": "x", "file": "/private/x", "error": "/private/y"}]
    got = lab.workbench.list_models()
    assert got["problems"] and "/private" not in json.dumps(got)


def test_no_presets_at_all_is_a_problem(lab):
    lab.fake.archs = []
    with pytest.raises(Problem, match="no model presets"):
        lab.workbench.list_models()
