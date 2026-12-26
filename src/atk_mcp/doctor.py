"""atk-mcp doctor: is this installation ready to use?

It sends two read requests, never opens the record store (opening it for the server creates tables
and marks interrupted work) and writes nothing.

The report is meant to be pasted into a bug report. It never holds a token, and the only path in it
is the settings file's own, with the home folder written as ~.
"""

import json
import os
import re
import sys
from collections.abc import Iterator
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import httpx

from . import config
from .client import Client, NeedsToken, Problem
from .grants import NAMES, enabled
from .store import state_folder

SETTINGS, UNREACHABLE, TOKEN = 3, 4, 5
TIMEOUT = 10  # seconds per request
SOURCES = {
    "option": "named with --config",
    "variable": "named by ATK_CONFIG",
    "checkout": "the source checkout's .env",
    "user": "the per-user file",
}


@dataclass(frozen=True)
class Check:
    name: str
    status: str  # ok, warn, fail or skip
    detail: str
    fix: str = ""
    code: int = 0  # the exit code a failure asks for


def ok(name: str, detail: str) -> Check:
    return Check(name, "ok", detail)


def warn(name: str, detail: str, fix: str) -> Check:
    return Check(name, "warn", detail, fix)


def skip(name: str, detail: str) -> Check:
    return Check(name, "skip", detail)


def fail(name: str, code: int, detail: str, fix: str) -> Check:
    return Check(name, "fail", detail, fix, code)


def private(text: str) -> str:
    """The text with the home folder written as ~."""
    try:
        home = str(Path.home())
    except RuntimeError:
        return text
    if home == Path(home).anchor:
        return text
    return re.sub(re.escape(home) + r"(?![\w.-])", "~", text)


# -- this computer


def check_source(source: config.Source) -> Check:
    if source.kind == "none":
        return warn(
            "settings",
            "No settings file. Only environment variables and defaults apply.",
            f"Create {source.path}, or name a file with --config or ATK_CONFIG.",
        )
    where = f"{source.path} ({SOURCES[source.kind]})"
    if os.name == "posix" and source.path.stat().st_mode & 0o077:
        return warn(
            "settings",
            f"{where} is open to other users of this computer.",
            "Allow only yourself to read and change it (chmod 600).",
        )
    return ok("settings", where)


def check_system() -> Check:
    if sys.platform in ("linux", "darwin"):
        return ok("system", "Linux." if sys.platform == "linux" else "macOS.")
    name = "Windows" if sys.platform == "win32" else "This system"
    return warn(
        "system", f"{name} is untested.", "Use Linux or macOS if something fails."
    )


def check_grants() -> Check:
    asked = {n for n in os.getenv("ATK_ENABLE", "").split(",") if n.strip()}
    granted = enabled()
    detail = (
        f"Allowed: {', '.join(sorted(granted))}."
        if granted
        else "Nothing is allowed. You can look and plan."
    )
    if unknown := len(asked - NAMES):
        return warn(
            "grants",
            f"{detail} {unknown} name(s) in ATK_ENABLE are unknown and ignored.",
            "Separate names with commas, without spaces. Known: "
            f"{', '.join(sorted(NAMES))}.",
        )
    return ok("grants", detail)


def check_state() -> Check:
    try:
        folder = state_folder()
    except Problem as exc:
        return fail("state", SETTINGS, str(exc), "Correct ATK_STATE or leave it empty.")
    if os.path.lexists(folder):
        usable = folder.is_dir() and os.access(folder, os.R_OK | os.W_OK | os.X_OK)
        detail = "The state folder exists."
    else:
        parent = next(p for p in folder.parents if os.path.exists(p))
        usable = parent.is_dir() and os.access(parent, os.W_OK | os.X_OK)
        detail = "The state folder will be created on the first start."
    if usable:
        return ok("state", detail)
    return fail(
        "state",
        SETTINGS,
        "The state folder is not a folder you can write to.",
        "Correct its permissions or set ATK_STATE to another folder.",
    )


def check_scoring() -> Check:
    """The optional set-up of score_samples. Never a failure."""
    if not any(os.getenv(name, "").strip() for name in config.SCORE_SETTINGS):
        return skip("scoring", "Likeness scores are not set up. They are optional.")
    try:
        config.score_setup()
    except config.NotSetUp as exc:
        fix = "Correct it, or leave the three ATK_SCORE settings empty."
        return warn("scoring", str(exc), fix)
    return ok(
        "scoring", "The files for likeness scores are there. Nothing was started."
    )


# -- AI Toolkit


def check_toolkit(transport: httpx.BaseTransport | None) -> Iterator[Check]:
    try:
        client = Client(transport=transport, timeout=TIMEOUT)
    except Problem as exc:
        yield fail(
            "toolkit", SETTINGS, str(exc), "Correct ATK_URL or ATK_TOKEN, then retry."
        )
        yield from skipped("The settings for AI Toolkit are not valid.")
        return
    answers = ok("toolkit", f"AI Toolkit answers at {client.url}.")
    token = bool(os.getenv("ATK_TOKEN"))
    try:
        client.read("/api/auth")
    except NeedsToken as exc:
        yield answers
        yield fail(
            "token",
            TOKEN,
            "AI Toolkit does not accept this ATK_TOKEN." if token else str(exc),
            f"{'Correct' if token else 'Set'} ATK_TOKEN in the settings file. It is the "
            "AI_TOOLKIT_AUTH value AI Toolkit was started with.",
        )
        yield skip("folders", "Not checked: AI Toolkit did not accept us.")
        return
    except Problem as exc:
        yield fail(
            "toolkit",
            UNREACHABLE,
            str(exc),
            "Start AI Toolkit's web UI on this computer and set ATK_URL to its address.",
        )
        yield from skipped("AI Toolkit did not answer.")
        return
    yield answers
    yield ok("token", "Accepted." if token else "No token needed.")
    yield check_folders(client)


def skipped(reason: str) -> Iterator[Check]:
    yield skip("token", f"Not checked: {reason}")
    yield skip("folders", f"Not checked: {reason}")


def readable(folder: Path) -> bool:
    """Relative folders fail: the UI resolves them against its own working folder."""
    try:
        return (
            folder.is_absolute()
            and folder.is_dir()
            and os.access(folder, os.R_OK | os.X_OK)
        )
    except (OSError, ValueError):
        return False


def check_folders(client: Client) -> Check:
    try:
        data = client.read("/api/settings")
    except Problem as exc:
        return fail(
            "folders", UNREACHABLE, str(exc), "Check AI Toolkit's web UI, then retry."
        )
    folders = {"training": "TRAINING_FOLDER", "datasets": "DATASETS_FOLDER"}
    unusable = [
        name
        for name, key in folders.items()
        if not (isinstance(data[key], str) and data[key] and readable(Path(data[key])))
    ]
    if unusable:
        return fail(
            "folders",
            SETTINGS,
            f"AI Toolkit's folder cannot be read here: {', '.join(unusable)}.",
            "In AI Toolkit's settings, use absolute paths of folders that exist and that you "
            "may read. AI Toolkit must run on this computer, not in a container that sees "
            "other paths.",
        )
    return ok("folders", "The training and datasets folders can be read.")


# -- the report


def run(
    explicit: str | None = None, transport: httpx.BaseTransport | None = None
) -> list[Check]:
    try:
        source = config.load(explicit)
    except Problem as exc:
        return [fail("settings", SETTINGS, str(exc), "Nothing else was checked.")]
    return [
        check_source(source),
        check_system(),
        check_grants(),
        check_state(),
        *check_toolkit(transport),
        check_scoring(),
    ]


def exit_code(checks: list[Check]) -> int:
    return min((c.code for c in checks if c.status == "fail"), default=0)


def report(checks: list[Check], as_json: bool) -> str:
    code = exit_code(checks)
    version = config.package_version()
    if as_json:
        rows = [{k: v for k, v in asdict(c).items() if k != "code"} for c in checks]
        data = {"version": version, "ok": code == 0, "exit_code": code, "checks": rows}
        return json.dumps(data, indent=2)
    lines = [f"{config.NAME} {version}"]
    for check in checks:
        lines.append(f"{check.status.upper():5} {check.name}: {check.detail}")
        if check.fix:
            lines.append(f"      {check.fix}")
    lines.append("Ready." if code == 0 else f"Not ready (exit code {code}).")
    return "\n".join(lines)


def main(
    explicit: str | None = None,
    as_json: bool = False,
    transport: httpx.BaseTransport | None = None,
) -> int:
    checks = [
        replace(c, detail=private(c.detail), fix=private(c.fix))
        for c in run(explicit, transport)
    ]
    print(report(checks, as_json))
    return exit_code(checks)
