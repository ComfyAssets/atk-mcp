"""An old job as the start of a new one: its recipe, without its pictures and its words."""

import copy
from typing import Any

from .client import Problem
from .recipe import config_of, items, section, word

PERSON = ["datasets", "trigger_word", "sample.samples"]  # always replaced
KEPT = frozenset(
    {"type", "training_folder", "sqlite_db_path", "device", "trigger_word"}
    | {"performance_log_every", "network", "save", "datasets", "train", "logging"}
    | {"model", "sample", "training_seed", "torch_profiler"}
)
# These belong to the old job alone: its name, its log folder and its first prompts.
LEFT = frozenset({"name", "log_dir", "first_sample"})
# The same inside the sections. use_wandb would send the samples to a cloud service.
LEFT_INSIDE = {
    "logging": ("use_wandb", "project_name", "run_name"),
    "save": ("hf_repo_id", "hf_private"),
    "train": ("start_step",),
}
# The user's own prompts, and what the trainer uses without them.
PROMPTS = {
    ("train", "negative_prompt"): None,
    ("train", "unconditional_prompt"): "",
    ("sample", "neg"): "",
}
TRAINER_SAMPLE_EVERY = 100  # SampleConfig, for a config that does not say it
CLASS = "diff_output_preservation_class"
# Of a dataset only what says how pictures are used, never which ones or with what words.
DATASET = frozenset(
    {"caption_ext", "caption_dropout_rate", "cache_latents", "cache_latents_to_disk"}
    | {
        "cache_text_embeddings",
        "network_weight",
        "resolution",
        "controls",
        "num_frames",
    }
    | {"shrink_video_to_frames", "auto_frame_count", "flip_x", "flip_y", "num_repeats"}
    | {"random_crop", "random_scale", "square_crop", "scale", "buckets", "fps"}
    | {"bucket_tolerance", "shuffle_tokens", "keep_tokens", "token_dropout_rate"}
    | {"loss_multiplier", "alpha_mask", "standardize_images"}
)
OTHER_PICTURES = (
    *("control_path", "control_path_1", "control_path_2", "control_path_3"),
    *("inpaint_path", "mask_path", "unconditional_path", "clip_image_path"),
    *("control_from_same_folder", "clip_image_from_same_folder"),
)


def process_to_copy(row: dict) -> dict:
    """A copy of the job's one process in the current format, or a Problem."""
    found = items(config_of(row), "process")
    if row.get("job_type") != "train" or len(found) != 1:
        raise Problem("This job is not a training with one process.")
    process = copy.deepcopy(found[0])
    parts = ("train", "save", "model", "sample")
    if not isinstance(process, dict) or not all(section(process, p) for p in parts):
        raise Problem("This job's config cannot be read, so it cannot be copied.")
    migrate(process)
    if process.get("type") != "diffusion_trainer":
        raise Problem("Only an ordinary LoRA training can be copied, not a slider.")
    refuse_extras(process)
    return process


def migrate(process: dict) -> None:
    """What the UI does when it opens an old job (migrateJobConfig in jobConfig.ts).

    The sample schedule that the trainer would assume is written down too.
    """
    if process.get("type") == "ui_trainer":
        process["type"] = "diffusion_trainer"
    model = process["model"]
    if "auto_memory" in model:
        model["layer_offloading"] = model.pop("auto_memory") or False
    process.setdefault("logging", {"log_every": 1, "use_ui_logger": True})
    sample = process["sample"]
    sample.setdefault("sample_every", TRAINER_SAMPLE_EVERY)
    if sample.get("sample_start_step") is None:
        sample["sample_start_step"] = 0  # the form shows 0, and null stops the trainer


def refuse_extras(process: dict) -> None:
    """Refuse what would bring in other pictures or another LoRA, or change the method."""
    datasets = items(process, "datasets")
    if len(datasets) != 1 or not isinstance(datasets[0], dict):
        raise Problem("Only a job with exactly one dataset can be copied.")
    samples = [s for s in items(process["sample"], "samples") if isinstance(s, dict)]
    controlled = any(k.startswith("ctrl_img") and s[k] for s in samples for k in s)
    if controlled or any(datasets[0].get(k) for k in OTHER_PICTURES):
        raise Problem("A job with control pictures or masks cannot be copied.")
    if not isinstance(process.get("network"), dict):
        raise Problem(
            "This job trains the whole model. Only LoRA trainings can be planned."
        )
    network, model = section(process, "network"), process["model"]
    if network.get("pretrained_lora_path") or model.get("lora_path"):
        raise Problem("This job starts from another LoRA, so it cannot be copied.")
    extra = [k for k, v in process.items() if v and k not in KEPT | LEFT]
    if extra:
        names = ", ".join(sorted(word(k) or "unnamed" for k in extra))
        raise Problem(f"This job uses parts that a plan cannot copy: {names}.")


def without_person(old: dict) -> tuple[dict, list[str]]:
    """The process without the old job's pictures and words, and what was dropped."""
    process = {k: copy.deepcopy(v) for k, v in old.items() if k in KEPT}
    dropped = [k for k in old if k in LEFT]
    for name, keys in LEFT_INSIDE.items():
        inside = section(process, name)
        dropped += [f"{name}.{key}" for key in keys if key in inside]
        for key in keys:
            inside.pop(key, None)
    for (name, key), empty in PROMPTS.items():
        if section(process, name).get(key):
            process[name][key] = empty
            dropped.append(f"{name}.{key}")
    if names(process["train"].get(CLASS), old.get("trigger_word")):
        process["train"][CLASS] = "person"
        dropped.append(f"train.{CLASS}")
    dataset = process["datasets"][0]
    process["datasets"] = [{k: v for k, v in dataset.items() if k in DATASET}]
    process["trigger_word"] = None
    process["sample"].pop("prompts", None)
    process["sample"]["samples"] = []
    return process, PERSON + sorted(dropped)


def names(text: Any, trigger: Any) -> bool:
    if not (isinstance(text, str) and isinstance(trigger, str) and trigger.strip()):
        return False
    return trigger.strip().casefold() in text.casefold()
