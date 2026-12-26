"""Model presets, read from the UI's model definitions (GET /api/model_archs), and list_models.

Ported from ai_toolkit_mcp/models.py of
https://github.com/griptape-ai/griptape-nodes-library-ai-toolkit-mcp (Apache License 2.0).
Changed: values that cannot be read are recorded, not skipped; the parser is stricter and follows
constants of the same file; a switch follows handleModelArchChange of AI Toolkit 0.14.6 (commit
6eb28f05499e115caab83de46e65756d60bd3c00); list_models was added. See THIRD_PARTY_NOTICES.md.

The UI ships each model's defaults as JavaScript source, for example
    "config.process[0].model.qtype": ["convrot8", "qfloat8"]   // [selected, unselected]
Only literal values are read from it. The code is never run.
"""

import copy
import json
import re
from dataclasses import dataclass, field
from typing import Any

from .client import Problem
from .template import default_job_config

UNKNOWN = object()  # an expression that is not a literal
UNDEFINED = object()  # JavaScript's undefined: the setting is removed
HIDDEN = "(computed fields)"  # in unreadable: the entry is not a plain object
PREFIX = "config.process[0]."
MODEL_PATH = f"{PREFIX}model.name_or_path"
EACH_DATASET = "datasets[x]."
CANNOT_READ = (
    "Some default values of this model cannot be read, so a plan could differ from AI Toolkit's"
    " own form. Set up one job with this model in the web UI and give that job as from_job."
)
NOT_IMAGE = (
    "Only presets of the group image can be planned. For another model set up one job in the web"
    " UI and give it as from_job."
)
NO_PRESETS = "AI Toolkit sent no model presets that can be read."

_NUMBER = re.compile(r"-?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?(?![\w$.])")
_IDENT = re.compile(r"[A-Za-z_$][\w$.]*")
_WORDS = {"true": True, "false": False, "null": None, "undefined": UNDEFINED}
_ENTRY = re.compile(r'\bname:\s*"([^"]+)",\s*label:\s*"([^"]*)"')
_CONSTANT = re.compile(r"^const ([A-Za-z_$][\w$]*) = ", re.MULTILINE)
_ERRORS = (ValueError, IndexError, RecursionError)


class _Parser:
    """Reads one JavaScript literal. Anything it is not sure about is UNKNOWN or a ValueError."""

    def __init__(self, text: str, pos: int = 0, constants: dict | None = None):
        self.s, self.i, self.constants = text, pos, constants or {}

    def ws(self) -> None:
        while self.i < len(self.s):
            if self.s[self.i].isspace():
                self.i += 1
            elif self.s.startswith("//", self.i):
                end = self.s.find("\n", self.i)
                self.i = len(self.s) if end < 0 else end
            elif self.s.startswith("/*", self.i):
                end = self.s.find("*/", self.i)
                self.i = len(self.s) if end < 0 else end + 2
            else:
                return

    def peek(self) -> str:
        self.ws()
        return self.s[self.i] if self.i < len(self.s) else ""

    def value(self) -> Any:
        ch = self.peek()
        if ch and ch in "\"'":
            return self.string()
        if ch == "[":
            return self.array()
        if ch == "{":
            return self.obj()
        if m := _NUMBER.match(self.s, self.i):
            self.i = m.end()
            text = m.group()
            return float(text) if any(c in text for c in ".eE") else int(text)
        if m := _IDENT.match(self.s, self.i):
            self.i = m.end()
            if self.peek() == "(":
                self.skip_call()
                return UNKNOWN
            word = m.group()
            return _WORDS[word] if word in _WORDS else self.constants.get(word, UNKNOWN)
        raise ValueError("not a literal")

    def string(self) -> str:
        quote, start = self.s[self.i], self.i
        self.i += 1
        while self.s[self.i] != quote:
            self.i += 2 if self.s[self.i] == "\\" else 1
        self.i += 1
        body = self.s[start + 1 : self.i - 1]
        if quote == "'":
            body = body.replace('\\"', '"').replace("\\'", "'").replace('"', '\\"')
        return json.loads(f'"{body}"')

    def end_of_item(self, closing: str) -> None:
        """After an item only a comma or the end may follow; else it was a longer expression."""
        if self.peek() == ",":
            self.i += 1
        elif self.peek() != closing:
            raise ValueError("not a literal")

    def array(self) -> list:
        self.i += 1
        out = []
        while self.peek() != "]":
            out.append(self.value())
            self.end_of_item("]")
        self.i += 1
        return out

    def obj(self) -> dict:
        self.i += 1
        out: dict = {}
        while self.peek() != "}":
            if self.peek() and self.peek() in "\"'":
                key = self.string()
            elif m := _IDENT.match(self.s, self.i):
                key, self.i = m.group(), m.end()
            else:
                raise ValueError("not a key")
            if self.peek() == ":":
                self.i += 1
                out[key] = self.value()
            else:
                out[key] = UNKNOWN  # shorthand, or a method
            self.end_of_item("}")
        self.i += 1
        return out

    def skip_call(self) -> None:
        depth = 0
        while self.i < len(self.s):
            ch = self.s[self.i]
            if ch in "\"'":
                self.string()
                continue
            depth += (ch == "(") - (ch == ")")
            self.i += 1
            if depth == 0:
                return


@dataclass
class ModelArch:
    name: str
    label: str
    group: str | None = None
    is_video: bool = False
    gate_url: str | None = None
    defaults: dict[str, list] = field(default_factory=dict)  # [selected, unselected]
    additional_sections: list[str] = field(default_factory=list)
    controls: list[str] = field(default_factory=list)
    # The default keys whose value for this model could not be read.
    unreadable: list[str] = field(default_factory=list)


def _holds_unknown(value: Any) -> bool:
    if isinstance(value, dict):
        return any(map(_holds_unknown, value.values()))
    if isinstance(value, list):
        return any(map(_holds_unknown, value))
    return value is UNKNOWN


def _constants(code: str) -> dict[str, Any]:
    """The module's own constants that are plain literals, such as defaultNameOrPath."""
    found = {}
    for m in _CONSTANT.finditer(code):
        parser = _Parser(code, m.end())
        try:
            value = parser.value()
            if parser.peek() == ";" and not _holds_unknown(value):
                found[m[1]] = value
        except _ERRORS:
            continue
    return found


def _after(code: str, i: int) -> int:
    """The place after the string or comment that starts at i, else after this character."""
    if code.startswith("//", i):
        end = code.find("\n", i)
        return len(code) if end < 0 else end
    if code.startswith("/*", i):
        end = code.find("*/", i + 2)
        return len(code) if end < 0 else end + 2
    quote, j = code[i], i + 1
    if quote not in "\"'`":
        return j
    while j < len(code) and code[j] != quote:
        if code[j] == "\n" and quote != "`":
            return i + 1  # not a string after all, such as a quote in a pattern
        j += 2 if code[j] == "\\" else 1
    return j + 1


def _objects(code: str) -> list[tuple[int, int]]:
    """Where every {...} of the code starts and ends, inner ones first."""
    found, opened, i = [], [], 0
    while i < len(code):
        if code[i] == "{":
            opened.append(i)
        elif code[i] == "}" and opened:
            found.append((opened.pop(), i))
        i = _after(code, i)
    return found


def _next_item(code: str, i: int, end: int) -> int:
    """The place after the comma that ends the item at i, or end."""
    depth = 0
    while i < end:
        if code[i] == "," and depth == 0:
            return i + 1
        depth += (code[i] in "([{") - (code[i] in ")]}")
        i = _after(code, i)
    return end


def _fields(code: str, start: int, end: int, constants: dict) -> dict[str, Any]:
    """The fields of the object from start to end; a value that is not a literal is UNKNOWN.

    A spread, a computed key or a method can bring in any field. It is recorded as HIDDEN.
    """
    parser, found = _Parser(code, start + 1, constants), {}
    while parser.peek() and parser.i < end:
        try:
            quoted = parser.peek() in "\"'"
            m = None if quoted else _IDENT.match(code, parser.i)
            key = parser.string() if quoted else m.group() if m else HIDDEN
            parser.i = m.end() if m else parser.i
        except _ERRORS:
            key = HIDDEN
        value_at = parser.i
        if key is not HIDDEN and parser.peek() == ":":
            value_at = parser.i = parser.i + 1
            try:
                found[key] = parser.value()
                if parser.peek() not in (",", "}"):
                    raise ValueError("a longer expression")
            except _ERRORS:
                found[key] = UNKNOWN
        elif key is not HIDDEN and parser.peek() in (",", "}"):
            found[key] = UNKNOWN  # shorthand
        else:
            found[HIDDEN] = UNKNOWN
        parser.i = _next_item(code, value_at, end)
    return found


def _place(key: str) -> tuple[bool, list[str]] | None:
    """Whether a default key is for each dataset, and its path; None when it is elsewhere."""
    if not key.startswith(PREFIX):
        return None
    path = key.removeprefix(PREFIX)
    each = path.startswith(EACH_DATASET)
    path = path.removeprefix(EACH_DATASET)
    return (each, path.split(".")) if re.fullmatch(r"\w+(\.\w+)*", path) else None


def _arch(name: str, label: str, fields: dict) -> ModelArch:
    look = fields.get

    def words(key: str) -> list[str]:
        value = look(key)
        if value is not None and not (
            isinstance(value, list) and all(isinstance(v, str) for v in value)
        ):
            unreadable.append(key)
            return []
        return value or []

    unreadable: list[str] = [HIDDEN] if HIDDEN in fields else []
    defaults = look("defaults")
    if defaults is not None and not isinstance(defaults, dict):
        unreadable.append("defaults")
    pairs = defaults if isinstance(defaults, dict) else {}
    readable = {}
    for key, pair in pairs.items():
        if not (isinstance(pair, list) and len(pair) == 2 and _place(key)):
            unreadable.append(key)
            continue
        readable[key] = pair
        if _holds_unknown(pair[0]):
            unreadable.append(key)
    path = readable.get(MODEL_PATH, [None])[0]
    if not (isinstance(path, str) and path.strip()) and MODEL_PATH not in unreadable:
        unreadable.append(MODEL_PATH)
    group, gate = look("group"), look("gateUrl")
    if gate is UNKNOWN:
        unreadable.append("gateUrl")
    return ModelArch(
        name=name,
        label=label,
        group=group if isinstance(group, str) else None,
        is_video=look("isVideoModel") is True,
        gate_url=gate if isinstance(gate, str) else None,
        defaults=readable,
        additional_sections=words("additionalSections"),
        controls=words("controls"),
        unreadable=unreadable,
    )


def parse_model_archs(payload: dict) -> dict[str, ModelArch]:
    """Every preset by name. A later module replaces an earlier one, as in the UI."""
    modules = payload.get("modules") if isinstance(payload, dict) else None
    archs: dict[str, ModelArch] = {}
    for module in modules if isinstance(modules, list) else ():
        code = module.get("code") if isinstance(module, dict) else None
        if not isinstance(code, str):
            continue
        constants = _constants(code)
        objects = _objects(code)
        for m in _ENTRY.finditer(code):
            # Inner objects come first, so the first one around the name is the entry.
            around = (o for o in objects if o[0] < m.start() < o[1])
            start, end = next(around, (0, 0))
            fields = _fields(code, start, end, constants) if end else {HIDDEN: UNKNOWN}
            archs[m[1]] = _arch(m[1], m[2], fields)
    return archs


# Switching to a model


def _plain(value: Any) -> Any:
    """A copy as JSON.stringify writes it: undefined leaves an object, and is null in a list."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items() if v is not UNDEFINED}
    if isinstance(value, list):
        return [None if v is UNDEFINED else _plain(v) for v in value]
    return value


def _assign(process: dict, key: str, value: Any) -> None:
    each, (*parents, leaf) = _place(key)
    for node in process["datasets"] if each else [process]:
        for parent in parents:
            if not isinstance(node.get(parent), dict):
                node[parent] = {}
            node = node[parent]
        if value is UNDEFINED:
            node.pop(leaf, None)
        else:
            node[leaf] = _plain(value)


def _offloading(model: dict, offered: bool) -> None:
    names = ("text_encoder", "transformer")
    percents = {f"layer_offloading_{name}_percent": 1.0 for name in names}
    if not offered:
        for key in ("layer_offloading", *percents):
            model.pop(key, None)
    elif "layer_offloading" not in model:
        model |= {"layer_offloading": False} | percents


def _dataset(old: dict, arch: ModelArch) -> dict:
    """The dataset with the fields that the form shows for this model."""
    sections = arch.additional_sections
    controls = [f"control_path_{n}" for n in (1, 2, 3)]
    new = {k: v for k, v in old.items() if k not in ("control_path", *controls)}
    new["controls"] = list(arch.controls)
    if "datasets.multi_control_paths" in sections:
        new |= dict.fromkeys(controls)
    elif "datasets.control_path" in sections:
        new["control_path"] = None
    if "datasets.num_frames" not in sections:
        new["num_frames"] = 1
    if "datasets.auto_frame_count" not in sections:
        new.pop("auto_frame_count", None)
    return new


def apply_model(process: dict, archs: dict[str, ModelArch], name: str) -> None:
    """Switch a process of the form to another model the way the form's model menu does.

    The process has no control pictures and no prompts yet, so nothing of those is moved.
    """
    current, new = archs.get(process["model"]["arch"]), archs[name]
    if current is None or new.unreadable:
        raise Problem(CANNOT_READ)
    if current is new:
        return
    back = {k: pair[1] for k, pair in current.defaults.items() if k not in new.defaults}
    if any(map(_holds_unknown, back.values())):
        raise Problem(CANNOT_READ)
    model = process["model"]
    if "model.low_vram" not in new.additional_sections:
        model["low_vram"] = False
    _offloading(model, "model.layer_offloading" in new.additional_sections)
    model["arch"] = name
    process["datasets"] = [_dataset(d, new) for d in process["datasets"]]
    for key, value in back.items():
        _assign(process, key, copy.deepcopy(value))
    for key, (selected, _) in new.defaults.items():
        _assign(process, key, selected)


# The tool


def preset_process(archs: dict[str, ModelArch], name: str) -> dict:
    """The form's first process after this image model was chosen in it, or a Problem."""
    if name not in archs:
        raise Problem("Unknown model. Take a name from list_models.")
    if archs[name].group != "image":
        raise Problem(NOT_IMAGE)
    process = default_job_config()["config"]["process"][0]
    apply_model(process, archs, name)
    if not process["model"].get("name_or_path"):
        raise Problem(CANNOT_READ)
    return process


def can_plan(archs: dict[str, ModelArch], name: str) -> bool:
    try:
        return bool(preset_process(archs, name))
    except Problem:
        return False


class Models:
    def list_models(self, group: str | None = None) -> dict:
        """List the models that AI Toolkit's form for a new job offers, by label, all or one group (such as image or video). plan_new_training takes the name in model when can_plan is true: an image model whose default values can all be read. For another model, set up one job in AI Toolkit's web UI and plan from that job. gated means that Hugging Face gives the files only to accounts that accepted the model's terms, so AI Toolkit needs a token. This does not say whether a model is already downloaded."""
        answer = self.client.read("/api/model_archs")
        archs = parse_model_archs(answer)
        if not archs:
            raise Problem(NO_PRESETS)
        groups = sorted({a.group for a in archs.values() if a.group})
        if group is not None and group not in groups:
            raise Problem(f"Unknown group. The groups are: {', '.join(groups)}.")
        shown = [a for a in archs.values() if group in (None, a.group)]
        failed = answer.get("errors")
        problems = []
        if isinstance(failed, list) and failed:
            # Not their text: it can hold a path.
            problems.append(
                f"AI Toolkit could not load {len(failed)} of its model files."
            )
        return {
            "groups": groups,
            "models": [
                {
                    "model": a.name,
                    "label": a.label,
                    "group": a.group,
                    "gated": a.gate_url is not None,
                    "can_plan": can_plan(archs, a.name),
                    "unreadable": a.unreadable,
                }
                for a in sorted(shown, key=lambda a: a.label.casefold())
            ],
            "problems": problems,
        }
