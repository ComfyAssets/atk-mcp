"""run_experiment and get_experiment: one plan, run at most once."""

import json
import re
import threading

import pytest
from filelock import Timeout

from atk_mcp.client import Problem
from atk_mcp.runner import Workbench
from atk_mcp.store import StorageError


def exp(plan_id: str) -> str:
    return plan_id.replace("plan-", "exp-")


def test_without_the_grant_nothing_is_sent(lab):
    with pytest.raises(Problem, match="train_start"):
        lab.workbench.run_experiment(lab.plan_action("start"))
    assert lab.fake.acts == []


@pytest.mark.parametrize(
    "action, needed",
    [
        ("start", "train_start"),
        ("save_now", "train_save"),
        ("sample_now", "train_save"),
        ("stop", "train_stop"),
    ],
)
def test_each_action_needs_its_own_grant(lab, grant, action, needed):
    others = {"train_create", "train_start", "train_save", "train_stop"} - {needed}
    grant(*others)
    if action != "start":
        lab.running("j1", step=612, last_save=500)
    got = lab.workbench.plan_job_action(lab.done_job, action)
    assert got["needs_grant"] == needed and got["granted"] is False
    with pytest.raises(Problem, match=needed):
        lab.workbench.run_experiment(got["plan_id"])
    assert lab.fake.acts == []


def test_planning_sends_nothing(lab):
    lab.plan_action("start")
    lab.running("j1", step=612, last_save=500)
    for action in ("save_now", "sample_now", "stop"):
        lab.plan_action(action)
    assert lab.fake.acts == []


def test_an_expired_plan_is_refused(lab, grant):
    grant("train_start")
    plan = lab.plan_action("start")
    entry = lab.workbench.store.get("plan", plan)
    lab.workbench.store.put(plan, entry | {"expires": 1})
    with pytest.raises(Problem, match="expired"):
        lab.workbench.run_experiment(plan)
    assert lab.fake.acts == []


def test_a_busy_plan_can_be_run_later(lab, grant):
    grant("train_start")
    lab.job("j2", name="theirs", status="queued")
    plan = lab.plan_action("start")
    assert lab.run(plan)["state"] == "busy"
    lab.set("j2", status="completed")
    assert lab.run(plan)["state"] == "complete"


@pytest.mark.parametrize("kind", ["timeout", "500", "html"])
def test_a_lost_reply_is_unknown_and_never_repeated(lab, grant, kind):
    grant("train_start")
    plan = lab.plan_action("start")
    lab.fake.fail_next(kind)
    assert lab.run(plan)["state"] == lab.run(plan)["state"] == "unknown"
    lab.workbench = lab.new_workbench()  # the server was started again
    assert lab.run(plan)["state"] == "unknown"
    assert lab.fake.acts == ["/api/jobs/j1/start"]


def test_the_intent_is_stored_before_the_request(lab, grant):
    grant("train_start")
    plan, seen = lab.plan_action("start"), []
    lab.fake.on_act = lambda path: seen.append(
        lab.workbench.store.get("exp", exp(plan))
    )
    lab.run(plan)
    assert [r["state"] for r in seen] == ["running", "running"]
    assert seen[0]["requests"] == [{"request": "start", "outcome": "sent"}]
    assert seen[1]["requests"] == [
        {"request": "start", "outcome": "confirmed"},
        {"request": "queue_start", "outcome": "sent"},
    ]


def test_an_intent_that_cannot_be_stored_sends_nothing(lab, grant, monkeypatch):
    grant("train_start")
    plan, put = lab.plan_action("start"), lab.workbench.store.put

    def full(key, body):
        if key.startswith("exp-") and body["requests"]:
            raise StorageError("The disk is full.")
        put(key, body)

    monkeypatch.setattr(lab.workbench.store, "put", full)
    assert lab.run(plan)["state"] == "failed"
    assert lab.fake.acts == []


@pytest.mark.parametrize("lost_after", ["request", "reply"])
def test_a_worker_that_dies_leaves_unknown(lab, grant, monkeypatch, lost_after):
    """The outcome is never written, as after a crash. A new server must not send again."""
    grant("train_start")
    plan, store = lab.plan_action("start"), lab.workbench.store
    put = store.put

    def crashed(key, body):
        sent = key.startswith("exp-") and body["requests"]
        if sent and (body["requests"][0]["outcome"] != "sent" or lab.fake.acts):
            raise StorageError("gone")
        put(key, body)

    monkeypatch.setattr(store, "put", crashed)
    if lost_after == "request":
        lab.fake.fail_next("timeout")
    lab.workbench.run_experiment(plan)
    for thread in threading.enumerate():
        if thread.name == exp(plan):
            thread.join(20)
    lab.workbench = lab.new_workbench()
    done = lab.workbench.run_experiment(plan)
    assert done["state"] == "unknown"
    assert done["requests"] == [{"request": "start", "outcome": "sent"}]
    assert lab.fake.acts == ["/api/jobs/j1/start"]


def test_a_refused_request_is_failed(lab, grant):
    grant("train_start")
    plan = lab.plan_action("start")
    lab.fake.on_act = lambda path: lab.fake.jobs.pop("j1")
    done = lab.run(plan)
    assert done["state"] == "failed"
    assert done["requests"] == [{"request": "start", "outcome": "refused"}]


def test_an_unexpected_error_hides_its_text(lab, grant, monkeypatch, caplog):
    grant("train_start")
    plan = lab.plan_action("start")

    def broken(*args):
        raise RuntimeError("/home/x")

    monkeypatch.setattr(lab.client, "run_queue", broken)
    done = lab.run(plan)
    assert done["state"] == "unknown"  # nobody knows how far the request came
    assert "/home/" not in json.dumps(done) and "/home/" not in caplog.text


def test_no_tool_group_hides_a_method_of_another():
    """They share one class, so a name used twice would run the wrong code."""
    names = [
        name
        for base in Workbench.__bases__
        for name in vars(base)
        if not name.startswith("__")
    ]
    assert [n for n in set(names) if names.count(n) > 1] == []


# -- locks


def test_a_start_waits_for_no_other_start(lab, grant):
    grant("train_start")
    plan = lab.plan_action("start")
    with lab.workbench.store.lock():
        assert lab.run(plan)["state"] == "busy"
    assert lab.run(plan)["state"] == "complete"


def test_a_stop_is_held_up_by_its_own_job_only(lab, grant):
    grant("train_stop")
    lab.running("j1", step=612, last_save=500)
    plan, store = lab.plan_action("stop"), lab.workbench.store
    with store.lock(lab.done_job):
        assert lab.run(plan)["state"] == "busy"
    with store.lock(), store.lock(lab.workbench.job_handle("j2")):
        assert lab.run(plan)["state"] == "complete"


def test_a_lock_has_a_known_name(lab):
    for name in ("../worker", "job-1", ""):
        with pytest.raises(Problem):
            lab.workbench.store.lock(name)


def test_recovery_looks_at_the_lock_of_each_record(lab):
    store, other = lab.workbench.store, lab.workbench.job_handle("j2")
    keys = [f"exp-{n:024x}" for n in range(4)]
    for key, lock in zip(keys, (lab.done_job, other, "worker", "../x"), strict=True):
        store.put(key, {"state": "running", "lock": lock})
    with store.lock(lab.done_job):
        store.recover()
        assert [store.get("exp", k)["state"] for k in keys] == [
            *("running", "unknown", "unknown", "unknown")
        ]
        with pytest.raises(Timeout):
            store.lock(lab.done_job).acquire()
    store.recover()
    assert store.get("exp", keys[0])["state"] == "unknown"


def test_reading_an_experiment_notices_a_dead_worker(lab):
    key = f"exp-{1:024x}"
    lab.workbench.store.put(key, {"state": "running", "lock": lab.done_job})
    assert lab.workbench.get_experiment(key)["state"] == "unknown"


@pytest.mark.parametrize(
    "outcome, said",
    [("confirmed", "The save was requested"), ("sent", "whether the save request")],
)
def test_a_stop_interrupted_in_its_save_says_what_is_known(lab, outcome, said):
    key, store = f"exp-{1:024x}", lab.workbench.store
    record = {
        "state": "running",
        "lock": lab.done_job,
        "plan": {"operation": "stop", "save_first": True},
        "requests": [{"request": "save_now", "outcome": outcome}],
    }
    store.put(key, record)
    got = lab.workbench.get_experiment(key)
    assert got["state"] == "unknown"
    assert said in got["detail"] and "stop was not sent" in got["detail"]
    record["requests"].append({"request": "stop", "outcome": "sent"})
    store.put(key, record)
    assert "not sent" not in lab.workbench.get_experiment(key)["detail"]


# -- what a record shows


def test_plans_and_runs_have_handles_as_short_as_the_others(lab, grant):
    """32 hex characters look like a key, and a client's secret filter took them out."""
    grant("train_start")
    plan = lab.plan_action("start")
    assert re.fullmatch(r"plan-[a-f0-9]{24}", plan)
    assert lab.run(plan)["experiment_id"] == exp(plan)
    assert lab.plan_action("start") != plan


def test_a_record_holds_no_config_and_no_prompt(lab, grant):
    grant("train_create")
    done = lab.run(lab.plan_new(from_job=lab.done_job)["plan_id"])
    assert done["plan"] == {"operation": "create", "name": "fresh", "gpu_ids": "0"}
    text = json.dumps(done)
    assert "zetxil" not in text and str(lab.root) not in text and "lock" not in done


def test_a_finished_plan_is_read_without_a_grant(lab, grant):
    grant("train_start")
    plan = lab.plan_action("start")
    done = lab.run(plan)
    grant()
    assert lab.workbench.run_experiment(plan) == done
    [listed] = lab.workbench.list_experiments()["experiments"]
    assert (listed["operation"], listed["state"]) == ("start", "complete")


def test_unknown_handles_are_refused(lab):
    with pytest.raises(Problem, match="new plan"):
        lab.workbench.run_experiment(f"plan-{1:024x}")
    with pytest.raises(Problem, match="handle"):
        lab.workbench.get_experiment(f"exp-{1:024x}")
