"""Invented model presets, in the shape that AI Toolkit's UI transpiles them to."""

HEAD = """// UI entries. The answer holds JavaScript, which is never run.
"use strict";
Object.defineProperty(exports, "__esModule", { value: true });
const _samples = require("@/helpers/defaultSamples");
const defaultNameOrPath = "";
const AI_TOOLKIT_UI_MODELS = [
"""
START_MODEL = """    {
        name: "flex1",
        label: "Flex.1",
        group: "image",
        defaults: {
            // [selected, unselected]
            "config.process[0].model.name_or_path": ["ostris/Flex.1-alpha", defaultNameOrPath],
            "config.process[0].model.quantize": [true, false],
            "config.process[0].train.bypass_guidance_embedding": [true, false]
        },
        disableSections: ["network.conv"]
    },
"""
OTHERS = """    {
        name: "krea2",
        label: "Krea 2 (raw)",
        group: "image",
        gateUrl: "https://huggingface.co/krea/Krea-2-Raw",
        defaults: {
            "config.process[0].model.name_or_path": ["krea/Krea-2-Raw", defaultNameOrPath],
            "config.process[0].model.quantize": [true, false],
            "config.process[0].train.timestep_type": ["linear", "sigmoid"],
            "config.process[0].network.conv": [undefined, 16],
            "config.process[0].network.conv_alpha": [undefined, 16],
            "config.process[0].model.low_vram": [true, false],
            "config.process[0].datasets[x].cache_latents_to_disk": [true, false],
            "config.process[0].model.model_kwargs": [{ match: true, gone: undefined }, {}]
        },
        additionalSections: ["model.low_vram", "model.layer_offloading"]
    },
    {
        name: "odd_model",
        label: "Odd",
        group: "image",
        defaults: {
            "config.process[0].model.name_or_path": ["invented/odd", defaultNameOrPath],
            "config.process[0].train.lr": [pickRate(1, "a)"), 0.0001],
            "config.process[0].sample": [_samples.oddSamples, _samples.defaultSampleConfig]
        }
    },
    {
        name: "clip_model",
        label: "Clips",
        group: "video",
        isVideoModel: true,
        defaults: { "config.process[0].model.name_or_path": ["invented/clips", ""] }
    }
];
"""


def payload(code: str = HEAD + START_MODEL + OTHERS, *more: str) -> dict:
    """What /api/model_archs answers for these modules."""
    return {"modules": [{"id": "x", "code": c} for c in (code, *more)], "errors": []}


MODEL_PATH = '"config.process[0].model.name_or_path": ["invented/m", ""]'


def one(more: str) -> dict:
    """An answer with one image preset that has a model path and these defaults."""
    return entry(f"defaults: {{ {MODEL_PATH}, {more} }}")


def entry(fields: str) -> dict:
    """An answer with the form's first model and an image preset "m" with these fields."""
    mine = f'const mine = [{{ name: "m", label: "M", group: "image", {fields} }}];'
    return payload(HEAD + START_MODEL + "];", f"const RATE = 0.5;\n{mine}")
