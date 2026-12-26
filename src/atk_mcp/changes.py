"""Settings of a config by their path: reading, comparing and changing them."""

import re
from typing import Any

from .client import Problem
from .recipe import number, word

# A plan sets these itself, or they decide where files come from and go to.
FIXED = frozenset(
    {"type", "name", "device", "training_folder", "sqlite_db_path", "log_dir"}
    | {"trigger_word", "save.push_to_hub", "save.hf_repo_id", "save.hf_private"}
    | {"save.max_step_saves_to_keep", "model.arch", "train.skip_first_sample"}
    | {"train.start_step", "sample.samples", "sample.prompts", "datasets.is_reg"}
)
# JavaScript writes 1.0 as 1, so in a stored config these may look like whole numbers.
FRACTIONS = frozenset(
    {"lr", "guidance_scale", "network_weight", "caption_dropout_rate", "weight_decay"}
    | {"mask_min_value", "ema_decay", "diff_output_preservation_multiplier"}
    | {"blank_prompt_preservation_multiplier", "token_dropout_rate", "loss_multiplier"}
)
# The user's words and folders: never in an answer.
PRIVATE = frozenset(
    {"trigger_word", "training_folder", "sqlite_db_path", "sample.samples"}
    | {"datasets.folder_path", "model.name_or_path"}
)
# A setting whose name has one of these parts and whose value is text holds the user's words.
WORDS = re.compile(r"prompt|caption(?!_ext)|class|neg|trigger|instruction")
TEXT_LIMIT = 200


def is_fixed(path: str) -> bool:
    return path in FIXED or path.endswith(("_path", "_dir", "folder"))


def change(process: dict, path: str, value: Any) -> None:
    """Set one setting that exists. datasets means the one dataset."""
    if is_fixed(path):
        raise Problem(f"{shown(path)} cannot be changed in a plan.")
    node, (*parents, leaf) = process, path.split(".")
    for parent in parents:
        node = inside(node.get(parent))
    if leaf not in node or isinstance(node[leaf], dict):
        raise Problem(f"{shown(path)} is not a setting of the starting point.")
    if not fits(leaf, node[leaf], value):
        raise Problem(f"The value for {shown(path)} does not fit this setting.")
    node[leaf] = value


def shown(value: Any) -> str:
    """A path or a text setting for a message or an answer: only when it is a plain word."""
    return word(value) or "(text)"


def public(path: str, text: str) -> str | dict:
    """A text setting for an answer: of the user's own words only the length."""
    leaf = path.rsplit(".", 1)[-1]
    return {"text_length": len(text)} if WORDS.search(leaf) else shown(text)


def inside(value: Any) -> dict:
    if isinstance(value, list) and len(value) == 1:
        value = value[0]
    return value if isinstance(value, dict) else {}


def fits(leaf: str, old: Any, new: Any) -> bool:
    """Whether new keeps the JSON type of old. A whole number may replace a fraction."""
    if isinstance(old, bool):
        return isinstance(new, bool)
    if isinstance(old, int):
        return type(new) is int or (leaf in FRACTIONS and number(new) is not None)
    if isinstance(old, float):
        return number(new) is not None
    if isinstance(old, str) or (old is None and WORDS.search(leaf)):
        return is_text(new)
    return is_numbers(old) and is_numbers(new)


def is_text(value: Any) -> bool:
    """A choice or a few words. With a slash it could name a file or something to download."""
    return (
        isinstance(value, str)
        and len(value) <= TEXT_LIMIT
        and value.isprintable()
        and not set(value) & set("/\\")
    )


def is_numbers(value: Any) -> bool:
    return (
        isinstance(value, list) and bool(value) and all(type(v) is int for v in value)
    )


def flat(node: dict, before: str = "") -> dict[str, Any]:
    """Every setting by its path."""
    found = {}
    for key, value in node.items():
        path = f"{before}{key}"
        deeper = value if isinstance(value, dict) else None
        if path == "datasets":
            deeper = inside(value)
        found |= flat(deeper, f"{path}.") if deeper else {path: value}
    return found


def differences(base: dict, process: dict) -> dict[str, Any]:
    """The settings that differ from the base, without the user's words and folders."""
    old = flat(base)
    return {
        path: public(path, value) if isinstance(value, str) else value
        for path, value in flat(process).items()
        if path not in PRIVATE and (path not in old or old[path] != value)
    }
