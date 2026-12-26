"""Handles, experiment records, and what a new process makes of interrupted work."""

import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from filelock import Timeout

from atk_mcp.client import Problem
from atk_mcp.store import Store, state_folder

URL = "http://127.0.0.1:8675"


def exp(number):
    return f"exp-{number:024x}"


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("ATK_STATE", str(tmp_path / "state"))
    return Store(URL)


def insert(store, key, body):
    """A row as some other program could have left it."""
    with closing(sqlite3.connect(store.database)) as db, db:
        db.execute("INSERT INTO records VALUES(?,?)", (key, body))


def ids(rows):
    return [key for _, key, _, _ in rows]


# -- records and handles


def test_the_same_value_always_gives_the_same_handle(store):
    first = store.handle("job", {"id": "j1", "x": 1})
    assert first == Store(URL).handle("job", {"x": 1, "id": "j1"})
    assert first.startswith("job-") and first != store.handle("job", {"id": "j2"})
    assert store.get("job", first) == {"id": "j1", "x": 1}


def test_a_handle_of_another_kind_is_refused(store):
    with pytest.raises(Problem, match="Wrong handle"):
        store.get("plan", store.handle("job", {"id": "j1"}))


def test_an_unknown_handle_is_a_problem_unless_optional(store):
    with pytest.raises(Problem, match="Unknown handle"):
        store.get("job", "job-0")
    assert store.get("job", "job-0", optional=True) is None


def test_an_unknown_plan_asks_for_a_new_plan(store):
    """No tool lists plans, so there is no listing to refresh."""
    with pytest.raises(Problem, match="unknown or expired.*new plan") as caught:
        store.get("plan", "plan-0")
    assert "listing" not in str(caught.value)


def test_a_record_that_is_not_json_is_a_problem(store):
    insert(store, "job-1", "not json")
    with pytest.raises(Problem, match="cannot be read"):
        store.get("job", "job-1")


def test_each_address_has_its_own_records(store):
    key = store.handle("job", {"id": "j1"})
    assert Store("http://127.0.0.1:9").get("job", key, optional=True) is None


def test_only_the_owner_can_open_the_records(tmp_path, monkeypatch):
    monkeypatch.setenv("ATK_STATE", str(tmp_path / "state"))
    usual = os.umask(0o022)  # so that the folder's own mode decides, not a strict umask
    try:
        store = Store(URL)
    finally:
        os.umask(usual)
    assert store.root.stat().st_mode & 0o077 == 0


# -- where the records are


@pytest.mark.parametrize("value", [None, "", "  "])
def test_an_empty_state_setting_means_the_default_folder(monkeypatch, tmp_path, value):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("ATK_STATE", raising=False)
    if value is not None:
        monkeypatch.setenv("ATK_STATE", value)
    assert state_folder() == tmp_path / ".local/state/atk-mcp"


def test_a_relative_state_folder_is_refused(monkeypatch):
    """A client chooses the working directory, so the records would move with it."""
    monkeypatch.setenv("ATK_STATE", "records")
    with pytest.raises(Problem, match="ATK_STATE must be an absolute path"):
        state_folder()


def test_a_folder_that_cannot_be_used_is_a_problem_without_its_path(
    tmp_path, monkeypatch
):
    (tmp_path / "file").touch()
    monkeypatch.setenv("ATK_STATE", str(tmp_path / "file"))
    with pytest.raises(Problem, match="ATK_STATE") as e:
        Store(URL)
    assert str(tmp_path) not in str(e.value)


def test_a_broken_database_is_a_problem(store):
    Path(store.database).write_text("not a database" * 100, encoding="utf-8")
    with pytest.raises(Problem, match="ATK_STATE"):
        store.get("job", "job-1")


# -- listing experiments


def test_experiments_are_listed_newest_first_and_updates_keep_their_place(store):
    for number in (3, 1, 2):
        store.put(exp(number), {"state": "complete"})
    store.put(exp(3), {"state": "failed"})
    store.handle("job", {"id": "j1"})
    rows, more = store.experiments("1", [], None, 2)
    assert ids(rows) == [exp(2), exp(1)] and more
    rows, more = store.experiments("1", [], rows[-1][0], 2)
    assert ids(rows) == [exp(3)] and not more
    assert json.loads(rows[0][2]) == {"state": "failed"}


def test_experiments_can_be_filtered_beside_an_unreadable_record(store):
    store.put(exp(1), {"state": "complete"})
    store.put(exp(2), {"state": "failed"})
    with closing(sqlite3.connect(store.database)) as db, db:
        db.execute("UPDATE records SET body='oops' WHERE id=?", (exp(2),))
    where = "json_extract(e.body, '$.state') = ?"
    assert ids(store.experiments(where, ["complete"], None, 9)[0]) == [exp(1)]
    assert [json.loads(r[2]) for r in store.experiments("1", [], None, 9)[0]] == [
        {},
        {"state": "complete"},
    ]


# -- recovery and the worker lock


@pytest.mark.parametrize("state", ["running", "submitted"])
def test_interrupted_work_becomes_unknown_once_its_worker_is_gone(store, state):
    store.put(exp(1), {"state": state})
    with store.lock():
        assert Store(URL).get("exp", exp(1))["state"] == state
    found = Store(URL).get("exp", exp(1))
    assert found["state"] == "unknown" and "AI Toolkit" in found["detail"]


def test_recovery_leaves_finished_and_other_records_alone(store):
    store.put(exp(1), {"state": "complete"})
    store.put("plan-1", {"state": "running"})
    insert(store, exp(2), "not json")
    store.put(exp(3), {"state": "running"})
    again = Store(URL)
    assert again.get("exp", exp(1)) == {"state": "complete"}
    assert again.get("plan", "plan-1") == {"state": "running"}
    assert again.get("exp", exp(3))["state"] == "unknown"


def test_recovery_takes_no_lock_when_nothing_was_interrupted(store, monkeypatch):
    """Otherwise a second server's start could turn work away at the wrong moment."""
    store.put(exp(1), {"state": "complete"})
    taken = []
    monkeypatch.setattr(store, "lock", lambda: taken.append(1))
    store.recover()
    assert taken == []


def test_the_lock_is_shared_and_never_waits(store):
    with store.lock(), pytest.raises(Timeout):
        Store(URL).lock().acquire()
