"""Two jobs' configs side by side: prompts, sample settings and recipes. No scores, no files.

A side is a job's row after as_trained. Nothing here returns a prompt, a trigger, a name or a path.
"""

import json
import math
from pathlib import Path
from typing import Any

from . import known
from .recipe import config_of, items, process_of, prompts, section

Triggered = dict[
    int, bool | None
]  # by prompt number; None when the job lost the prompt

OTHER_TEXT = "The texts differ."
ONE_TRIGGER = "Only one of the two prompts has its job's trigger."
ONE_JOB = "Only one job has this prompt."
OTHER_CONDITION = "The conditioning pictures differ or cannot be compared."
NO_TEXT = "Neither job has the text of this prompt any more."

DIFFERS, NOT_SET, RANDOM = "differs", "not set", "random"
OTHERS = "other settings"
MARK = "\0"  # stands for each job's own trigger
# SampleConfig of AI Toolkit: what decides a still picture, with the trainer's defaults.
SAMPLE_DEFAULTS = {
    "seed": 0,
    "walk_seed": False,
    "sample_steps": 20,
    "guidance_scale": 7,
    "width": 512,
    "height": 512,
    "sampler": "ddpm",
    "neg": "",
    "sigmas": None,
    "network_multiplier": 1,
    "guidance_rescale": 0,
    "adapter_conditioning_scale": 1,
    "refiner_start_at": 0.5,
    "extra_values": [],
    "do_cfg_norm": False,
}
# SampleItem: what one prompt can set for itself. Its seed has rules of its own.
ITEM = ("width", "height", "neg", "guidance_scale", "sample_steps", "sigmas")
ITEM += ("network_multiplier",)
# The options inside a prompt's text (GenerateImageConfig).
OPTIONS = {
    **{"w": "width", "h": "height", "d": "seed", "seed": "seed", "n": "neg"},
    **{"l": "guidance_scale", "cfg": "guidance_scale", "gr": "guidance_rescale"},
    **{"s": "sample_steps", "steps": "sample_steps"},
    **{"m": "network_multiplier", "network_multiplier": "network_multiplier"},
    **{"a": "adapter_conditioning_scale", "ref": "refiner_start_at"},
    **{"ctrl_img": "ctrl_img", "ctrl_idx": "ctrl_idx"},
}
# They name the job and its places, or only decide what is logged.
IDENTITY = frozenset(
    {"name", "training_folder", "sqlite_db_path", "log_dir", "device", "logging"}
    | {"performance_log_every"}
)


def as_trained(row: dict) -> dict:
    """The row with the job's name in the place of [name], in the whole config (preprocess_config)."""
    config = config_of(row)
    if "name" not in config:
        return row
    name = json.dumps(str(config["name"]))[1:-1]
    text = json.dumps(json.loads(row["job_config"])).replace("[name]", name)
    return row | {"job_config": text}


# -- values


def equal(one: Any, other: Any) -> bool:
    """1 and 1.0 are the same setting, 1 and true are not."""
    return isinstance(one, bool) == isinstance(other, bool) and one == other


def showable(name: str, value: Any, families: frozenset[str]) -> bool:
    if name in known.TEXTS:
        return False
    if value is None or isinstance(value, bool) or value in (NOT_SET, RANDOM):
        return True
    if isinstance(value, int | float):
        return math.isfinite(value)
    if isinstance(value, list):
        return all(type(v) in (int, float) and math.isfinite(v) for v in value)
    return known.choice(name, value, families)


def both(
    name: str, one: Any, other: Any, families: frozenset[str] = frozenset()
) -> dict:
    """The two values for an answer, or only that they differ."""
    if showable(name, one, families) and showable(name, other, families):
        return {"job": one, "compare_to": other}
    return {"value": DIFFERS}


# -- prompts


def neutral(row: dict, text: Any) -> Any:
    """A prompt as the trainer reads it, with a mark for the job's own trigger in the positive part.

    The options after it, such as --n or --d, keep the trigger as a plain word.
    """
    trigger = process_of(row).get("trigger_word")
    if not isinstance(text, str) or not isinstance(trigger, str):
        return text
    # inject_trigger_into_prompt, and only then the options are read.
    head, *others = text.replace("[trigger]", trigger).split("--")
    if trigger.strip():
        head = head.replace(trigger.strip(), MARK)
    return "--".join([head, *others])


def neutral_prompts(row: dict) -> list[str]:
    return [neutral(row, text) for text in prompts(process_of(row))]


def positive(text: str) -> str:
    """The trainer cuts off everything from the first option on."""
    return text.split("--")[0].strip()


def own_settings(row: dict) -> list[dict]:
    """What each prompt sets for itself, beside its text."""
    listed = items(section(process_of(row), "sample"), "samples")
    own = [item for item in listed if isinstance(item, dict)]
    return own + [{}] * (len(prompts(process_of(row))) - len(own))


def place(value: Any) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError
    try:
        return Path(value).resolve()
    except (OSError, RuntimeError):
        raise ValueError from None


def adapter_pictures(row: dict) -> list:
    """The adapter's test pictures: the trainer gives them to the prompts in turn."""
    given = section(process_of(row), "adapter").get("test_img_path")
    if given is None:
        return [None]
    if isinstance(given, str):
        given = [part.strip() for part in given.split(",") if part.strip()]
    return given if isinstance(given, list) and given else [""]


def conditions(row: dict) -> list[tuple[Path | None, ...] | None]:
    """The pictures that each prompt's sample starts from; None when that is not certain."""
    tests, found = adapter_pictures(row), []
    texts = zip(neutral_prompts(row), own_settings(row), strict=False)
    for number, (text, item) in enumerate(texts):
        control, first = item.get("ctrl_img"), item.get("ctrl_img_1")
        # The option in the text comes last and does not change the first of several pictures.
        used = [options(text).get("ctrl_img", control)]
        used += [control if first is None else first]
        used += [item.get("ctrl_img_2"), item.get("ctrl_img_3")]
        used += [tests[number % len(tests)]]
        try:
            found.append(tuple(None if v is None else place(v) for v in used))
        except ValueError:
            found.append(None)
    return found


def match_prompts(
    rows: tuple[dict, dict], kinds: tuple[Triggered, Triggered]
) -> tuple[dict[int, bool], list[dict]]:
    """The matched prompt numbers with whether they have the trigger, and why others do not match."""
    texts = [neutral_prompts(row) for row in rows]
    one, other = (conditions(row) for row in rows)
    matched, unmatched = {}, []
    for number in sorted({*kinds[0], *kinds[1]}):
        there = [number < len(side) for side in texts]
        if not all(there):
            reason = ONE_JOB if any(there) else NO_TEXT
        elif kinds[0][number] is not kinds[1][number]:
            reason = ONE_TRIGGER
        elif positive(texts[0][number]) != positive(texts[1][number]):
            reason = OTHER_TEXT
        elif one[number] is None or one[number] != other[number]:
            reason = OTHER_CONDITION
        else:
            matched[number] = bool(kinds[0][number])
            continue
        unmatched.append({"prompt": number, "reason": reason})
    return matched, unmatched


# -- sample settings


def clean(name: str, value: Any) -> Any:
    """No negative prompt is false, null or empty. The trainer fills in no trigger there."""
    return value or "" if name == "neg" else value


def shared_settings(row: dict) -> dict:
    """The settings of all samples of a job, as the trainer fills them in."""
    sample = section(process_of(row), "sample")
    return {
        name: clean(name, sample.get(name, default))
        for name, default in SAMPLE_DEFAULTS.items()
    }


def numeric(text: str) -> int | float | str:
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            continue
    return text


def options(text: str) -> dict:
    """What a prompt sets in its own text, such as --d 42. Unknown ones are kept together."""
    ours, others = {}, {}
    for part in text.split("--")[1:]:
        flag = part.split(" ")[0].strip()
        content = part[len(flag) :].strip()
        if name := OPTIONS.get(flag):
            ours[name] = content if name in known.TEXTS else numeric(content)
        else:
            others[flag] = content
    return ours | {"prompt_options": others}


def prompt_settings(row: dict) -> list[dict]:
    """The settings of each prompt: its own ones over those of the job."""
    shared, texts = shared_settings(row), neutral_prompts(row)
    found, seed = [], shared["seed"]
    for number, (text, item) in enumerate(zip(texts, own_settings(row), strict=False)):
        if shared["walk_seed"] and type(shared["seed"]) is int:
            seed = shared["seed"] + number
        # Without walk_seed the trainer keeps this seed for the prompts that follow.
        seed = seed if item.get("seed") is None else item["seed"]
        mine = {n: clean(n, item[n]) for n in ITEM if n in item}
        mine |= {"seed": seed, "ctrl_idx": item.get("ctrl_idx", 0)}
        used = shared | mine | options(text)
        used.pop("ctrl_img", None)  # a picture: see conditions
        if used["seed"] in (None, -1):
            used["seed"] = RANDOM
        found.append(used)
    return found


def compare_settings(rows: tuple[dict, dict], matched: list[int]) -> list[dict]:
    """The sample settings that differ: those of the jobs, then those of matched prompts."""
    one, other = (shared_settings(row) for row in rows)
    found = [
        {"setting": name, "prompt": None} | both(name, one[name], other[name])
        for name in SAMPLE_DEFAULTS
        if not equal(one[name], other[name])
    ]
    named_already = {entry["setting"] for entry in found}
    first, second = (prompt_settings(row) for row in rows)
    for number in matched:
        one, other = first[number], second[number]
        found += [
            {"setting": name, "prompt": number} | both(name, value, other[name])
            for name, value in one.items()
            if name not in named_already
            # Two random seeds are two seeds.
            and (RANDOM in (value, other[name]) or not equal(value, other[name]))
        ]
    return found


# -- recipes


def flat(value: Any, path: known.Path = ()) -> dict[known.Path, Any]:
    """Every setting by its path. Lists of sections have the position in it."""
    if isinstance(value, dict):
        pairs = list(value.items())
    elif isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
        pairs = list(enumerate(value))
    else:
        return {path: value}
    found = {}
    for key, inner in pairs:
        found |= flat(inner, (*path, key))
    return found


def recipe_settings(row: dict) -> dict[known.Path, Any]:
    """The job's settings by path, its sample prompts without the trigger."""
    process = {k: v for k, v in process_of(row).items() if k not in IDENTITY}
    found = flat(process)
    for path, value in found.items():
        if path[0] != "sample" or path[-1] not in ("prompt", "prompts"):
            continue
        many = isinstance(value, list)
        found[path] = [neutral(row, v) for v in value] if many else neutral(row, value)
    return found


def recipe_differences(rows: tuple[dict, dict], families: frozenset[str]) -> list[dict]:
    """The settings that differ between the two configs, without the user's words and places.

    Those that known.py does not have are one entry with their count: the name can be a word of
    the user's.
    """
    one, other = (recipe_settings(row) for row in rows)
    single = all(len(items(process_of(row), "datasets")) == 1 for row in rows)
    found, others = [], 0
    for path in dict.fromkeys([*one, *other]):
        values = one.get(path, NOT_SET), other.get(path, NOT_SET)
        if equal(*values):
            continue
        if not known.setting(path):
            others += 1
            continue
        # Plans name the settings of the one dataset without its position.
        short = path[:1] + path[2:] if single and path[0] == "datasets" else path
        name = ".".join(map(str, short))
        found.append({"setting": name} | both(path[-1], *values, families))
    if others:
        found.append({"setting": OTHERS, "value": DIFFERS, "count": others})
    return found


# -- datasets


def folders(row: dict) -> set[Path] | None:
    """The folders that a job names for its pictures, or None when that is not certain."""
    found = set()
    for dataset in items(process_of(row), "datasets"):
        if not isinstance(dataset, dict):
            return None
        named = dataset.get("dataset_path")
        named = dataset.get("folder_path") if named is None else named
        try:
            found |= {place(v) for v in (named if isinstance(named, list) else [named])}
        except ValueError:
            return None
    return found or None


def dataset_relation(rows: tuple[dict, dict]) -> str:
    one, other = (folders(row) for row in rows)
    if one is None or other is None:
        return "unknown"
    return "same_folder" if one == other else "different_folders"
