"""plan_new_training: a complete config for a new job, checked and described, not sent."""

import copy
import json
import math
import re
import sys
from pathlib import Path
from typing import Annotated, Any

from pydantic import Field

from . import outputs
from .base_job import process_to_copy, without_person
from .changes import change, differences
from .client import Problem, check_gpu_ids
from .datasets import DatasetHandle, named, prompt_holds
from .jobs import JobHandle
from .models import MODEL_PATH, ModelArch, parse_model_archs, preset_process
from .recipe import number, recipe, section
from .store import digest
from .template import UI_DATABASE, default_job_config

NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}")
# replace_env_vars_in_string in AI Toolkit's toolkit/config.py.
PLACEHOLDER = re.compile(r"\$\{([^}]+)\}")
CONTINUES = (
    "The output folder of this name already exists, and AI Toolkit would continue from the files"
    " in it. Choose another name."
)
NOT_SENT = "Nothing was sent to AI Toolkit. Running the plan creates the job and does not start it."
Changes = Annotated[
    dict[str, bool | int | float | str | list[int]],
    Field(description="Settings by path, such as train.lr or datasets.resolution."),
]


def check_words(name: str, trigger: str | None, prompts: list[str]) -> None:
    if not NAME.fullmatch(name):
        raise Problem(
            "A name has up to 100 letters, digits, dots, hyphens and underscores, and starts"
            " with a letter or digit."
        )
    if trigger is not None and (not trigger.strip() or trigger != trigger.strip()):
        raise Problem(
            "The trigger is empty or has spaces around it. Use null for none."
        )
    if not prompts or not all(p.strip() for p in prompts):
        raise Problem("Give at least one sample prompt, and no empty one.")


def refuse_placeholders(config: dict) -> None:
    """The trainer replaces ${NAME} by a variable of its environment, which holds a token, and
    prints the config into its log. It searches the whole file, so this does too.
    """
    if PLACEHOLDER.search(json.dumps(config, ensure_ascii=False, indent=2)):
        raise Problem(
            "The config holds a dollar sign with an opening brace, which AI Toolkit replaces by a"
            " value of its environment. Remove it from the words, settings, folders or old job."
        )


def refuse_leftover(training: Path, name: str) -> None:
    try:
        leftover = outputs.folder(training, name).exists()
    except OSError:
        raise Problem(outputs.UNREADABLE) from None
    if leftover:
        raise Problem(CONTINUES)


def counted(process: dict, part: str, name: str) -> int:
    value = section(process, part).get(name)
    if type(value) is not int or value < 1:
        raise Problem(f"{part}.{name} must be a whole number above zero.")
    return value


def complete(
    process: dict, folders: dict, folder: Path, trigger: str | None, prompts: list[str]
) -> None:
    """Fill in what belongs to the new job, and the settings that a plan always uses."""
    process["training_folder"] = str(folders["training"])
    process["sqlite_db_path"] = UI_DATABASE
    process["device"] = "mps" if sys.platform == "darwin" else process.get("device")
    process["device"] = process["device"] or "cuda"
    process["trigger_word"] = trigger
    process["datasets"][0]["folder_path"] = str(folder)
    process["sample"]["samples"] = [{"prompt": p} for p in prompts]
    process["train"]["skip_first_sample"] = False
    steps = counted(process, "train", "steps")
    every = counted(process, "save", "save_every")
    keep = math.ceil(steps / every) + 1
    process["save"] |= {"push_to_hub": False, "max_step_saves_to_keep": keep}
    if process["train"].get("diff_output_preservation") and trigger is None:
        raise Problem("diff_output_preservation needs a trigger.")


def whole(value: Any) -> int:
    return int(number(value) or 0)


def expected(process: dict) -> dict:
    """How many files the trainer will write (BaseSDTrainProcess.run)."""
    train, sample = process["train"], process["sample"]
    last = (
        train["steps"] - 1
    )  # the loop never reaches the last number; the end does its own
    every, first = whole(sample.get("sample_every")), sample.get("sample_start_step")
    # The multiples of every from first to last; step 0 has its own round.
    before = (max(whole(first), 1) - 1) // every if every > 0 else 0
    between = max(last // every - before, 0) if every > 0 else 0
    rounds = 0 if train.get("disable_sampling") else between + 2
    return {
        "checkpoints": last // process["save"]["save_every"] + 1,
        "samples": rounds * len(sample["samples"]),
    }


def gate_warnings(process: dict, archs: dict | None, token: bool) -> list[str]:
    """Whether the job loads the files of a gated preset that AI Toolkit may not be able to get."""
    if token:
        return []
    if archs is None:
        return [
            "The model presets could not be read, so it is unknown whether the model is gated."
        ]
    model = process["model"]
    arch: ModelArch | None = archs.get(model.get("arch"))
    if arch is None or not arch.gate_url:
        return []
    preset = arch.defaults.get(MODEL_PATH)
    if preset and preset[0] != model.get("name_or_path"):
        return []  # a copy from elsewhere
    return [
        "This model is gated on Hugging Face and AI Toolkit has no token, so the download can fail."
    ]


def warnings(process: dict, counts: dict, with_trigger: list[bool]) -> list[str]:
    found, trigger = [], process["trigger_word"]
    if missing := counts["without_caption"]:
        found.append(
            f"{missing} of {counts['pictures']} pictures are without a caption."
        )
    if linked := counts["linked_folders"]:
        found.append(
            f"{linked} linked sub-folders were left out: the trainer does not read them."
        )
    if trigger and (
        missing := counts["with_caption"] - counts["captions_with_trigger"]
    ):
        found.append(
            f"{missing} of {counts['with_caption']} captions are without the trigger. AI Toolkit"
            " puts it in front of them while it trains."
        )
    if trigger and all(with_trigger):
        found.append(
            "Every prompt holds the trigger, so no sample would show bleed: the subject"
            " appearing where it was not asked for. Add a prompt without the trigger."
        )
    if process["train"].get("disable_sampling"):
        found.append("Sampling is off, so the prompts are not used.")
    return found


class NewTraining:
    def plan_new_training(
        self,
        name: str,
        dataset: DatasetHandle,
        trigger: str | None,
        prompts: list[str],
        from_job: JobHandle | None = None,
        model: str | None = None,
        steps: int | None = None,
        changes: Changes | None = None,
        gpu_ids: str = "0",
    ) -> dict:
        """Plan a new LoRA training: check it, store it for 15 minutes and return a plan_id. Nothing is created or started. Give exactly one starting point: from_job copies the recipe of an old job without its dataset, trigger and prompts (dropped lists what was left out; technical dataset settings such as resolution stay), and model takes a preset from list_models. trigger is the word that calls the subject, or null. prompts are the sample prompts; include one without the trigger, to see bleed. changes sets existing settings by path, for example {"train.lr": 0.0002, "datasets.resolution": [1024]}; folders, the model and what the plan sets itself cannot be changed. Every scheduled save is kept; extra save_now files can push old ones out. When sampling is on, samples start at step 0. settings lists what differs from the starting point; of prompts and other free text it gives only the length. Show the person the settings, the counts and the warnings before running the plan."""
        if (from_job is None) == (model is None):
            raise Problem("Give exactly one starting point: from_job or model.")
        check_words(name, trigger, prompts)
        check_gpu_ids(gpu_ids)
        changes = changes or {}
        if steps is not None and "train.steps" in changes:
            raise Problem("Give the steps once: in steps or in changes.")
        if any(row.get("name") == name for row in self.client.jobs()):
            raise Problem("AI Toolkit already has a job with this name.")
        start, dropped, archs = self._start(from_job, model)
        process = copy.deepcopy(start)
        for path, value in changes.items():
            change(process, path, value)
        if steps is not None:
            process["train"]["steps"] = steps
        folders, folder = self.client.settings(), self._dataset_folder(dataset)
        complete(process, folders, folder, trigger, prompts)
        config = default_job_config()
        config["config"] = {"name": name, "process": [process]}
        refuse_placeholders(config)
        binding = self.create_binding(name, config, dataset)
        counts = binding["counts"]
        with_trigger = [prompt_holds(p, trigger, name) for p in prompts]
        if not counts["pictures"]:
            raise Problem("This dataset has no pictures.")
        head = {"operation": "create", "name": name, "gpu_ids": gpu_ids}
        about = {
            "recipe": recipe(process),
            "settings": differences(start, process),
            "dropped": dropped,
            "dataset": counts,
            "prompts": {"count": len(prompts), "with_trigger": with_trigger},
            "expected": expected(process),
            "warnings": warnings(process, counts, with_trigger)
            + gate_warnings(process, archs, folders["hf_token_set"]),
            "note": NOT_SENT,
        }
        return (
            head | about | self.preview(head | {"config": config, "binding": binding})
        )

    def create_binding(self, name: str, config: dict, dataset: str) -> dict:
        """What must still be true when a create plan runs. A Problem when it cannot run.

        Make it again from the plan's own body right before the job is created, and compare.
        """
        training = self.client.settings()["training"]
        refuse_leftover(training, name)
        process = config["config"]["process"][0]
        extension = process["datasets"][0].get("caption_ext") or "txt"
        folder = self._dataset_folder(dataset)
        trigger = process["trigger_word"]
        counts = self._count(folder, extension, trigger and named(trigger, name))
        return {
            "address": self.client.url,
            "name": name,
            "config": digest(config),
            "folders": digest([str(training), str(folder)]),
            "output_folder_exists": False,
            "dataset": dataset,
            "counts": counts,
        }

    def _start(
        self, from_job: str | None, model: str | None
    ) -> tuple[dict, list[str], dict[str, ModelArch] | None]:
        """The process to start from, what was dropped from it, and the presets if readable."""
        if from_job is None:
            archs = self._presets()
            return preset_process(archs, model), [], archs
        old = process_to_copy(self._row(from_job))
        process, dropped = without_person(old)
        try:
            archs = self._presets() or None
        except Problem:
            archs = None
        return process, dropped, archs

    def _presets(self) -> dict[str, ModelArch]:
        return parse_model_archs(self.client.read("/api/model_archs"))
