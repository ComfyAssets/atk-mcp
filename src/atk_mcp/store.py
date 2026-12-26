"""Handles, plans and experiment records, in one SQLite file per AI Toolkit address."""

import hashlib
import json
import os
import re
import sqlite3
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

from filelock import FileLock, Timeout

from .config import Problem

DEFAULT_FOLDER = "~/.local/state/atk-mcp"
WORKER = "worker"  # the lock of work that needs the GPU or makes a job
LOCK = re.compile(r"worker|job-[a-f0-9]{24}")
UNAVAILABLE = "The local records cannot be used. Check ATK_STATE and its permissions."
UNKNOWN = "Unknown handle. Refresh the listing."
# No tool lists plans, so there is nothing to refresh.
UNKNOWN_PLAN = "This plan is unknown or expired. Make a new plan."
INTERRUPTED = "The worker was interrupted."
CHECK = "Check AI Toolkit before planning again."
# Plans that write caption files and send AI Toolkit nothing.
CAPTION_OPERATIONS = frozenset({"edit_captions", "restore_captions"})
# CASE keeps json_extract from ever seeing invalid JSON.
ACTIVE = """id >= 'exp-' AND id < 'exp.'
    AND CASE WHEN json_valid(body) THEN json_extract(body, '$.state') END
    IN ('running', 'submitted')"""
# Experiments by insertion order. A body that is not a JSON object reads as an empty one. The
# unary + keeps SQLite from choosing the id index and sorting instead.
EXPERIMENTS = """SELECT c.seq AS seq, r.id AS id, c.at AS created,
    CASE WHEN NOT json_valid(r.body) THEN '{}'
         WHEN json_type(r.body) = 'object' THEN r.body ELSE '{}' END AS body
    FROM created c JOIN records r ON r.id = c.id
    WHERE +c.id >= 'exp-' AND +c.id < 'exp.'"""


class StorageError(Problem):
    """The record store could not be used. Never a statement about a record's content."""


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def state_folder() -> Path:
    """The folder that holds one subfolder of records per AI Toolkit address."""
    named = os.getenv("ATK_STATE", "").strip() or DEFAULT_FOLDER
    try:
        folder = Path(named).expanduser()
    except RuntimeError:
        raise Problem("The home folder for ATK_STATE was not found.") from None
    if not folder.is_absolute():
        # The client chooses the working directory, so the records would move with it.
        raise Problem("ATK_STATE must be an absolute path.")
    return folder


def interrupted(body: dict) -> str:
    """What a record without a living worker still tells. Each request is noted before it goes."""
    plan, requests = body.get("plan"), body.get("requests")
    if isinstance(plan, dict) and plan.get("operation") in CAPTION_OPERATIONS:
        if not requests:
            return (
                f"{INTERRUPTED} It had not begun to write, so no caption was written."
            )
        return (
            f"{INTERRUPTED} result says which captions are as planned now. The others were not"
            " written or changed later. plan_caption_restore undoes what was written."
        )
    if isinstance(plan, dict) and plan.get("operation") == "stop":
        if requests == [{"request": "save_now", "outcome": "confirmed"}]:
            return f"{INTERRUPTED} The save was requested, and the stop was not sent. {CHECK}"
        if requests == [{"request": "save_now", "outcome": "sent"}]:
            return (
                f"{INTERRUPTED} It is unknown whether the save request arrived, and the stop was"
                f" not sent. {CHECK}"
            )
    return f"{INTERRUPTED} {CHECK}"


class Store:
    def __init__(self, url: str):
        self.root = state_folder() / digest(url)[:16]
        self.database = self.root / "records.sqlite"
        try:
            self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        except OSError:
            raise StorageError(UNAVAILABLE) from None
        with self._open() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS records(id TEXT PRIMARY KEY, body TEXT)"
            )
            # The order and time of the first insert, which later writes never change.
            db.execute(
                "CREATE TABLE IF NOT EXISTS created(seq INTEGER PRIMARY KEY,"
                " id TEXT UNIQUE NOT NULL, at TEXT NOT NULL)"
            )
        self.recover()

    @contextmanager
    def _open(self) -> Iterator[sqlite3.Connection]:
        """One connection and one transaction: committed, or rolled back on any error."""
        try:
            with closing(sqlite3.connect(self.database)) as db, db:
                yield db
        except sqlite3.Error:
            raise StorageError(UNAVAILABLE) from None

    # Records

    def put(self, key: str, body: Any) -> None:
        """Insert or update in place."""
        at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self._open() as db:
            # Only experiments are listed by creation, so only they are dated.
            db.execute(
                "INSERT OR IGNORE INTO created(id, at)"
                " SELECT ?, ? WHERE ? >= 'exp-' AND ? < 'exp.'",
                (key, at, key, key),
            )
            db.execute(
                "INSERT INTO records(id, body) VALUES(?,?)"
                " ON CONFLICT(id) DO UPDATE SET body = excluded.body",
                (key, json.dumps(body)),
            )

    def get(self, kind: str, key: str, optional: bool = False) -> Any:
        if not key.startswith(kind + "-"):
            raise Problem("Wrong handle type.")
        with self._open() as db:
            row = db.execute("SELECT body FROM records WHERE id=?", (key,)).fetchone()
        if row is None:
            if optional:
                return None
            raise Problem(UNKNOWN_PLAN if kind == "plan" else UNKNOWN)
        try:
            return json.loads(row[0])
        except (TypeError, ValueError, RecursionError):
            raise Problem("This record is damaged and cannot be read.") from None

    def handle(self, kind: str, value: Any) -> str:
        """Store the value under a name made from its content: the same value, the same name."""
        key = f"{kind}-{digest(value)[:24]}"
        self.put(key, value)
        return key

    def experiments(
        self, where: str, params: list, after: int | None, limit: int
    ) -> tuple[list[tuple[int, str, str, str]], bool]:
        """One page of experiments, newest first, and whether another page follows.

        where is SQL over e.body, a valid JSON object; it never holds a caller's text, which goes
        into params. after is the seq of the previous page's last row. Rows are (seq, id, body,
        created).
        """
        below = "" if after is None else " AND e.seq < ?"
        bound = [*params, *([] if after is None else [after]), limit + 1]
        with self._open() as db:
            rows = db.execute(
                f"SELECT seq, id, body, created FROM ({EXPERIMENTS}) e"
                f" WHERE ({where}){below} ORDER BY e.seq DESC LIMIT ?",
                bound,
            ).fetchall()
        return rows[:limit], len(rows) > limit

    # Work

    def lock(self, name: str = WORKER) -> FileLock:
        """The lock a worker holds from before its record exists until the record is final.

        The record names it in "lock". Creating and starting share one; a job that is saved,
        sampled or stopped has its own, named by the job's handle.
        """
        if not LOCK.fullmatch(name):
            raise Problem("This is not the name of a lock.")
        return FileLock(self.root / f"{name}.lock", timeout=0, thread_local=False)

    def recover(self) -> None:
        """Mark experiments that a dead worker left active as unknown.

        A live worker, in this process or another, holds the lock that its record names, and then
        the record stays. With nothing to recover no lock is touched: taking it could turn work
        away.
        """
        with self._open() as db:
            rows = db.execute(
                f"SELECT id, json_extract(body, '$.lock') FROM records WHERE {ACTIVE}"
            ).fetchall()
        owned: dict[str, list[str]] = {}
        for key, name in rows:
            known = isinstance(name, str) and LOCK.fullmatch(name)
            owned.setdefault(name if known else WORKER, []).append(key)
        for name, keys in owned.items():
            self._recover(name, keys)

    def _recover(self, name: str, keys: list[str]) -> None:
        try:
            with self.lock(name), self._open() as db:
                # Still active, now that nobody can hold the lock: its worker is gone.
                for key in keys:
                    row = db.execute(
                        f"SELECT body FROM records WHERE id = ? AND {ACTIVE}", (key,)
                    ).fetchone()
                    if row:
                        db.execute(
                            "UPDATE records SET body = json_set(body, '$.state', 'unknown',"
                            " '$.detail', ?) WHERE id = ?",
                            (interrupted(json.loads(row[0])), key),
                        )
        except Timeout:
            pass
        except OSError:
            raise StorageError(UNAVAILABLE) from None
