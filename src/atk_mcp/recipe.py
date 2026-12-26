"""The settings of a job, read from its config. A value that is not set is null."""

import json
import math
import re
from typing import Any

# A setting's name or choice, such as adamw8bit: never a path or a sentence.
WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:+-]{0,59}")


def word(value: Any) -> str | None:
    return value if isinstance(value, str) and WORD.fullmatch(value) else None


def number(value: Any) -> int | float | None:
    known = type(value) in (int, float) and math.isfinite(value)
    return value if known else None


def section(parent: Any, name: str) -> dict:
    value = parent.get(name) if isinstance(parent, dict) else None
    return value if isinstance(value, dict) else {}


def items(parent: dict, name: str) -> list:
    value = parent.get(name)
    return value if isinstance(value, list) else []


def config_of(row: dict) -> dict:
    """The job's config section: its name and its processes. Empty when it cannot be read."""
    try:
        return section(json.loads(row.get("job_config")), "config")
    except (TypeError, ValueError, RecursionError):
        return {}


def process_of(row: dict) -> dict:
    """The one process of a job that the UI made."""
    found = items(config_of(row), "process")
    return found[0] if found and isinstance(found[0], dict) else {}


def family(process: dict) -> str | None:
    return word(section(process, "model").get("arch"))


def planned_steps(process: dict) -> int | float | None:
    return number(section(process, "train").get("steps"))


def total_steps(row: dict) -> int | float | None:
    """The steps a job will reach. The trainer follows the config; the row can be out of date."""
    planned = planned_steps(process_of(row))
    return row.get("total_steps") if planned is None else planned


def network(process: dict) -> dict | None:
    found = section(process, "network")
    if not found:
        return None
    kind = word(found.get("type"))
    # The trainer ignores the rank then, and lokr_full_rank is on unless it is turned off.
    full = (kind or "").lower() == "lokr" and bool(found.get("lokr_full_rank", True))
    rank = found.get("rank") if found.get("rank") is not None else found.get("linear")
    alpha = found.get("linear_alpha", found.get("alpha"))
    return {
        "type": kind,
        "rank": None if full else number(rank),
        "alpha": None if full else number(alpha),
        "full_rank": full,
    }


def resolutions(datasets: list[dict]) -> list[int]:
    found = set()
    for dataset in datasets:
        value = dataset.get("resolution")
        found.update(
            v for v in (value if isinstance(value, list) else [value]) if number(v)
        )
    return sorted(found)


def prompts(process: dict) -> list[str]:
    sample = section(process, "sample")
    texts = [s.get("prompt") for s in items(sample, "samples") if isinstance(s, dict)]
    return [t for t in texts or items(sample, "prompts") if isinstance(t, str)]


def recipe(process: dict) -> dict | None:
    """What decides the result, without any text of the user's. None without a training."""
    train, save = section(process, "train"), section(process, "save")
    if not train:
        return None
    sample = section(process, "sample")
    datasets = [d for d in items(process, "datasets") if isinstance(d, dict)]
    lr = train.get("lr")
    return {
        "family": family(process),
        "steps": planned_steps(process),
        "learning_rate": number(lr) if number(lr) is not None else word(lr),
        "optimizer": word(train.get("optimizer")),
        "batch_size": number(train.get("batch_size")),
        "network": network(process),
        "datasets": len(datasets),
        "resolutions": resolutions(datasets),
        "save_every": number(save.get("save_every")),
        "max_step_saves_to_keep": number(save.get("max_step_saves_to_keep")),
        "sampling": {
            "enabled": not train.get("disable_sampling", False),
            "every": number(sample.get("sample_every")),
            "prompts": len(prompts(process)),
            "sample_steps": number(sample.get("sample_steps")),
            "guidance_scale": number(sample.get("guidance_scale")),
            "width": number(sample.get("width")),
            "height": number(sample.get("height")),
            "seed": number(sample.get("seed")),
            "walk_seed": flag(sample.get("walk_seed")),
        },
        "preservation": {
            "diff_output_preservation": bool(train.get("diff_output_preservation")),
            "diff_output_preservation_multiplier": number(
                train.get("diff_output_preservation_multiplier")
            ),
            "blank_prompt_preservation": bool(train.get("blank_prompt_preservation")),
            "blank_prompt_preservation_multiplier": number(
                train.get("blank_prompt_preservation_multiplier")
            ),
            "regularization_datasets": sum(bool(d.get("is_reg")) for d in datasets),
        },
        "trigger_set": bool(process.get("trigger_word")),
    }


def flag(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def private_text(row: dict, process: dict) -> dict:
    """The user's own words in a job, for a caller that asked for them."""
    return {
        "info": row.get("info"),
        "trigger_word": process.get("trigger_word"),
        "sample_prompts": prompts(process),
        "model": section(process, "model").get("name_or_path"),
        "preservation_class": section(process, "train").get(
            "diff_output_preservation_class"
        ),
    }
