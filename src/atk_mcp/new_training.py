"""plan_new_training: a complete config for a new job, checked and described, not sent."""

import copy
import json
import math
import re
import sys
from collections.abc import Iterable
from itertools import chain, islice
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
KEEPS_ALL = "save.max_step_saves_to_keep is set so that the plan keeps every scheduled checkpoint."
PRESET_MEMORY = (
    "A preset uses AI Toolkit's default memory settings, which may not fit this GPU. A plan from"
    " a finished job of the same model keeps settings that already ran here."
)
STEPS_SHOWN = 20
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


def scheduled(process: dict) -> tuple[range, range]:
    """The steps of the saves and samples inside the trainer's loop (BaseSDTrainProcess.run).

    The loop never reaches the last step. The end writes its own file and samples, and the
    samples of step 0 come before the loop.
    """
    steps, sample = process["train"]["steps"], process["sample"]
    save_every = process["save"]["save_every"]
    saves = range(save_every, steps, save_every)
    every, first = whole(sample.get("sample_every")), sample.get("sample_start_step")
    if every < 1:
        return saves, range(0)
    # The first multiple of every that is not before first, and not 0.
    start = (max(whole(first), 1) - 1) // every * every + every
    return saves, range(start, steps, every)


def size(steps: range) -> int:
    """len() fails for a range with more numbers than an index can have."""
    return max(0, (steps.stop - 1 - steps.start) // steps.step + 1)


def listed(steps: Iterable[int], count: int) -> dict:
    """The first steps of a list that can be very long, and how many there are."""
    return {"count": count, "steps": list(islice(steps, STEPS_SHOWN))}


def expected(process: dict) -> dict:
    """The files that the trainer will write, and at which steps."""
    (saves, samples), end = scheduled(process), process["train"]["steps"]
    checkpoints, rounds = size(saves) + 1, size(samples) + 2
    sample_steps = listed(chain([0], samples, [end]), rounds)
    if process["train"].get("disable_sampling"):
        rounds, sample_steps = 0, listed([], 0)
    return {
        "checkpoints": checkpoints,
        "save_steps": listed(chain(saves, [end]), checkpoints),
        "samples": rounds * len(process["sample"]["samples"]),
        "sample_steps": sample_steps,
    }


def schedule_warnings(process: dict) -> list[str]:
    """What a run that is shorter than its schedules does not give."""
    (saves, samples), found = scheduled(process), []
    if not saves:
        found.append(
            f"The run ends before its first scheduled save (every {saves.step} steps). It gives"
            " only the final file, and no other checkpoint to compare."
        )
    if not samples and not process["train"].get("disable_sampling"):
        found.append(
            "No samples are scheduled between the start and the end of the run. It gives only the"
            " first and the last samples."
        )
    return found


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
            " puts it in front of them while it trains, but not in a regularisation dataset."
            " Caption dropout can leave out any caption at some steps."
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
        """Plan a new LoRA training: check it, store it for 15 minutes and return a plan_id. Nothing is created or started. Give exactly one starting point: from_job copies the recipe of an old job without its dataset, trigger and prompts (dropped lists what was left out; technical dataset settings such as resolution stay), and model takes a preset from list_models. trigger is the word that calls the subject, or null. prompts are the sample prompts; include one without the trigger, to see bleed. changes sets existing settings by path, for example {"train.lr": 0.0002, "datasets.resolution": [1024]}; folders, the model and what the plan sets itself cannot be changed. Every scheduled save is kept; extra save_now files can push old ones out. When sampling is on, samples start at step 0. settings lists what differs from the starting point; of prompts and other free text it gives only the length. starting_point and dataset name what the plan starts from. expected gives the steps of the saves and samples, with the first 20 of each. Show the person the starting point, the dataset, the settings, the counts and the warnings before running the plan."""
        if (from_job is None) == (model is None):
            raise Problem("Give exactly one starting point: from_job or model.")
        check_words(name, trigger, prompts)
        check_gpu_ids(gpu_ids)
        changes = changes or {}
        if steps is not None and "train.steps" in changes:
            raise Problem("Give the steps once: in steps or in changes.")
        if any(row.get("name") == name for row in self.client.jobs()):
            raise Problem("AI Toolkit already has a job with this name.")
        start, origin, dropped, archs = self._start(from_job, model)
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
            "starting_point": origin,
            "recipe": recipe(process),
            "settings": differences(start, process),
            "dropped": dropped,
            "dataset": {"dataset": dataset, "name": folder.name} | counts,
            "prompts": {"count": len(prompts), "with_trigger": with_trigger},
            "expected": expected(process),
            "warnings": warnings(process, counts, with_trigger)
            + schedule_warnings(process)
            + gate_warnings(process, archs, folders["hf_token_set"])
            + ([PRESET_MEMORY] if from_job is None else []),
            "note": NOT_SENT,
            "notes": [KEEPS_ALL],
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
    ) -> tuple[dict, dict, list[str], dict[str, ModelArch] | None]:
        """The process to start from, where it is from, what was dropped, and the presets if
        readable."""
        if from_job is None:
            archs = self._presets()
            return preset_process(archs, model), {"model": model}, [], archs
        row = self._row(from_job)
        process, dropped = without_person(process_to_copy(row))
        origin = {"job": from_job, "name": outputs.shown_name(row.get("name"))}
        try:
            archs = self._presets() or None
        except Problem:
            archs = None
        return process, origin, dropped, archs

    def _presets(self) -> dict[str, ModelArch]:
        return parse_model_archs(self.client.read("/api/model_archs"))
