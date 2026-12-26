"""plan_job_action, and what each action does to a synthetic AI Toolkit."""

import json
import os

import pytest
from aitk_fake import weights
from conftest import UNCERTAIN

from atk_mcp.client import Problem

START = ["/api/jobs/j1/start", "/api/queue/0/start"]


# -- start


def test_start_queues_the_job_and_runs_its_queue(lab, grant):
    grant("train_start")
    done = lab.run(lab.plan_action("start"))
    assert done["state"] == "complete" and done["result"]["job_state"] == "queued"
    assert lab.fake.acts == START


def test_someone_elses_waiting_job_blocks_a_start(lab, grant):
    grant("train_start")
    lab.job("j2", name="theirs", status="queued", gpu_ids="0")
    done = lab.run(lab.plan_action("start"))
    assert done["state"] == "busy" and "theirs" in done["detail"]
    assert lab.fake.acts == []


@pytest.mark.parametrize("state", ["queued", "running", "stopping"])
@pytest.mark.parametrize("gpu_ids", ["1", "0,1", "1,2"])
def test_a_shared_gpu_is_enough_to_block(lab, grant, state, gpu_ids):
    grant("train_start")
    lab.set("j1", gpu_ids="1")
    lab.job("j2", name="theirs", status=state, gpu_ids=gpu_ids)
    done = lab.run(lab.plan_action("start"))
    assert done["state"] == "busy" and "theirs" in done["detail"]
    assert lab.fake.acts == []


def test_a_job_on_another_gpu_does_not_block(lab, grant):
    grant("train_start")
    lab.job("j2", name="theirs", status="running", gpu_ids="10", pid=os.getpid())
    assert lab.run(lab.plan_action("start"))["state"] == "complete"


def test_a_stopped_job_whose_process_lives_blocks_a_start(lab, grant):
    grant("train_start")
    lab.set("j1", status="stopped", pid=os.getpid())
    done = lab.run(lab.plan_action("start"))
    assert done["state"] == "busy" and "another program" in done["detail"]
    assert lab.fake.acts == []


def test_another_ended_job_whose_process_lives_blocks_a_start(lab, grant):
    grant("train_start")
    lab.job("j2", name="theirs", status="stopped", pid=os.getpid())
    done = lab.run(lab.plan_action("start"))
    assert done["state"] == "busy" and "theirs" in done["detail"]


def test_the_plan_already_names_what_blocks(lab):
    lab.job("j2", name="theirs", status="queued")
    got = lab.workbench.plan_job_action(lab.done_job, "start")
    assert "theirs" in got["blocked_by"][0]


@pytest.mark.parametrize("state", ["queued", "stopped"])
def test_a_blocker_with_a_path_as_its_name_is_named_by_its_handle(lab, grant, state):
    grant("train_start")
    lab.job("j2", name="collection/private-run", status=state, pid=os.getpid())
    plan = lab.workbench.plan_job_action(lab.done_job, "start")
    done = lab.run(plan["plan_id"])
    assert done["state"] == "busy"
    for text in (plan["blocked_by"][0], done["detail"]):
        assert lab.workbench.job_handle("j2") in text and "private-run" not in text


def test_a_start_that_was_not_queued_does_not_run_the_queue(lab, grant):
    """Someone deleted or stopped the job between the two requests."""
    grant("train_start")
    plan = lab.plan_action("start")
    read = lab.client.jobs

    def jobs(*args, **kwargs):
        if lab.fake.acts:
            lab.set("j1", status="stopped")
        return read(*args, **kwargs)

    lab.client.jobs = jobs
    done = lab.run(plan)
    assert done["state"] == "partial" and "stopped" in done["detail"]
    assert lab.fake.acts == START[:1]


def test_a_job_that_joins_the_queue_in_between_keeps_it_from_running(lab, grant):
    grant("train_start")
    plan = lab.plan_action("start")
    lab.fake.on_act = lambda path: lab.job("j2", name="theirs", status="queued")
    done = lab.run(plan)
    assert done["state"] == "partial" and "theirs" in done["detail"]
    assert lab.fake.acts == START[:1]


def in_between(lab, change):
    """Do this after the first start request, before the job is read back."""
    lab.fake.on_act = lambda path: path.endswith("j1/start") and change()


def test_an_ended_job_that_still_lives_keeps_the_queue_from_running(lab, grant):
    grant("train_start")
    plan = lab.plan_action("start")
    in_between(
        lab, lambda: lab.job("j2", name="theirs", status="stopped", pid=os.getpid())
    )
    done = lab.run(plan)
    assert done["state"] == "partial" and "theirs" in done["detail"]
    assert lab.fake.acts == START[:1]


@pytest.mark.parametrize("change", ["gpu", "config", "checkpoint"])
def test_a_job_changed_between_the_requests_does_not_run_the_queue(lab, grant, change):
    grant("train_start")
    plan = lab.plan_action("start")
    newer = lab.training / "mabel" / "mabel_000000900.safetensors"
    changes = {
        "gpu": lambda: lab.set("j1", gpu_ids="1"),
        "config": lambda: lab.edit_config("j1", "train.steps", 9000),
        "checkpoint": lambda: newer.write_bytes(b"x"),
    }
    in_between(lab, changes[change])
    done = lab.run(plan)
    assert done["state"] == "partial" and "changed" in done["detail"]
    assert "did not send the queue start" in done["detail"]
    assert lab.fake.acts == START[:1]


def test_a_start_says_that_it_continues(lab):  # the newest step file is 750
    got = lab.workbench.plan_job_action(lab.done_job, "start")
    assert got["mode"] == "resume" and got["from_step"] == 750


def test_a_job_without_files_starts_from_the_beginning(lab):
    lab.job("j2", name="new")
    job = lab.workbench.job_handle("j2")
    got = lab.workbench.plan_job_action(job, "start")
    assert got["mode"] == "first" and got["from_step"] == 0


def test_the_final_file_says_where_a_finished_job_continues(lab):
    """The trainer takes the newest file, and that is the final one after a complete run."""
    path = lab.training / "mabel" / "mabel.safetensors"
    path.write_bytes(weights(1000))
    got = lab.workbench.plan_job_action(lab.done_job, "start")
    assert got["from_step"] == 1000
    assert any("1000 steps" in w for w in got["warnings"])
    lab.edit_config("j1", "train.steps", 2000)
    got = lab.workbench.plan_job_action(lab.done_job, "start")
    assert got["from_step"] == 1000 and got["warnings"] == []


@pytest.mark.parametrize("junk", [b"", b"\xff" * 20, weights(None), weights(5)[:-3]])
def test_an_unreadable_final_file_is_said(lab, junk):
    (lab.training / "mabel" / "mabel.safetensors").write_bytes(junk)
    got = lab.workbench.plan_job_action(lab.done_job, "start")
    assert got["from_step"] == 750 and any("final" in w for w in got["warnings"])


def test_a_start_step_in_the_config_wins(lab):
    lab.edit_config("j1", "train.start_step", 100)
    got = lab.workbench.plan_job_action(lab.done_job, "start")
    assert got["mode"] == "resume" and got["from_step"] == 100


def test_an_uncertain_folder_gives_no_mode(lab):
    lab.misplace("j1", {"training_folder": "output"}, None)
    got = lab.workbench.plan_job_action(lab.done_job, "start")
    assert got["mode"] is got["from_step"] is None and got["warnings"]


@pytest.mark.parametrize("process, name", UNCERTAIN)
def test_a_start_from_an_uncertain_folder_is_not_run(lab, grant, process, name):
    """A new checkpoint there would go unnoticed, so the plan cannot be checked."""
    grant("train_start")
    lab.misplace("j1", process, name)
    got = lab.workbench.plan_job_action(lab.done_job, "start")
    assert any("not be run" in w for w in got["warnings"])
    with pytest.raises(Problem, match="unknown which step"):
        lab.workbench.run_experiment(got["plan_id"])
    assert lab.fake.acts == []


@pytest.mark.parametrize("removed", [0, 1])
def test_both_halves_of_a_split_checkpoint_belong_to_the_plan(lab, grant, removed):
    """Wan 2.2 writes two files per save and loads both. One of them is the older one."""
    grant("train_start")
    folder = lab.training / "mabel"
    for path in folder.glob("*.safetensors"):
        path.unlink()
    halves = [
        folder / f"mabel_000000750_{n}_noise.safetensors" for n in ("high", "low")
    ]
    for path in halves:
        path.write_bytes(b"x")
    plan = lab.plan_action("start")
    halves[removed].unlink()
    with pytest.raises(Problem, match="changed"):
        lab.workbench.run_experiment(plan)
    assert lab.fake.acts == []


def test_a_gpu_in_use_is_a_warning_only(lab, grant):
    grant("train_start")
    lab.fake.gpus[0]["memory"]["used"] = 4096
    got = lab.workbench.plan_job_action(lab.done_job, "start")
    assert any("4096 MiB" in w for w in got["warnings"])
    done = lab.run(got["plan_id"])
    assert done["state"] == "complete"
    assert any("4096 MiB" in w for w in done["warnings"])


def test_only_the_jobs_own_gpus_count(lab):
    lab.fake.gpus[0]["memory"]["used"] = 9000
    lab.set("j1", gpu_ids="1")
    (lab.training / "mabel" / "mabel.safetensors").unlink()
    assert lab.workbench.plan_job_action(lab.done_job, "start")["warnings"] == []


def test_a_new_checkpoint_after_the_plan_is_refused(lab, grant):
    grant("train_start")
    plan = lab.plan_action("start")
    (lab.training / "mabel" / "mabel_000000900.safetensors").write_bytes(b"x")
    with pytest.raises(Problem, match="changed"):
        lab.workbench.run_experiment(plan)
    assert lab.fake.acts == []


@pytest.mark.parametrize("path", ["model.name_or_path", "extra.token"])
def test_a_start_with_a_placeholder_is_refused(lab, grant, path):
    """The trainer would put its environment, with a token, into the job's log."""
    grant("train_start", "train_stop")
    plan = lab.plan_action("start")
    lab.edit_config("j1", path, "${HF_TOKEN}")
    with pytest.raises(Problem, match="dollar sign"):
        lab.workbench.plan_job_action(lab.done_job, "start")
    with pytest.raises(Problem, match="dollar sign"):
        lab.workbench.run_experiment(plan)
    assert lab.fake.acts == []


def test_a_placeholder_does_not_keep_a_job_from_being_stopped(lab, grant):
    grant("train_stop")
    lab.edit_config("j1", "model.name_or_path", "${HF_TOKEN}")
    lab.running("j1", step=612, last_save=500)
    assert lab.run(lab.plan_action("stop"))["state"] == "complete"


STRAYS = ["mabel-backup.safetensors", "mabel_old.pt", "mabel_notes"]


@pytest.mark.parametrize("stray", STRAYS)
def test_a_newer_file_that_only_looks_like_the_jobs_own_is_refused(lab, grant, stray):
    """The trainer loads the newest file whose name starts with the job's name."""
    grant("train_start")
    plan = lab.plan_action("start")
    (lab.training / "mabel" / stray).write_bytes(b"x")
    with pytest.raises(Problem, match=stray):
        lab.workbench.run_experiment(plan)
    with pytest.raises(Problem, match=stray):
        lab.workbench.plan_job_action(lab.done_job, "start")
    assert lab.fake.acts == []


def test_a_stray_file_alone_is_what_the_trainer_would_load(lab):
    lab.job("j2", name="new")
    folder = lab.training / "new"
    folder.mkdir()
    (folder / "new-copy.safetensors").write_bytes(b"x")
    with pytest.raises(Problem, match="new-copy"):
        lab.workbench.plan_job_action(lab.workbench.job_handle("j2"), "start")


def test_the_trainers_own_file_is_never_to_be_moved(lab):
    """The name of this job is the beginning of optimizer.pt."""
    lab.job("j2", name="opt")
    folder = lab.training / "opt"
    folder.mkdir()
    (folder / "optimizer.pt").write_bytes(b"x")
    with pytest.raises(Problem, match="from optimizer.pt") as refused:
        lab.workbench.plan_job_action(lab.workbench.job_handle("j2"), "start")
    said = str(refused.value)
    assert "Never move AI Toolkit's own files" in said and "copy you made" in said
    assert "web UI" in said


def test_files_that_the_trainer_passes_over_do_not_block_a_start(lab, grant):
    grant("train_start")
    folder = lab.training / "mabel"
    for name in ("mabel_refiner.safetensors", "mabel_t2i.pt", "other.safetensors"):
        (folder / name).write_bytes(b"x")
    (folder / "mabel_LoRA_000000900.safetensors").write_bytes(b"x")
    got = lab.workbench.plan_job_action(lab.done_job, "start")
    assert got["from_step"] == 750
    assert lab.run(got["plan_id"])["state"] == "complete"


def test_a_job_with_an_embedding_continues_from_its_named_lora(lab):
    lab.configure("j1", embedding={"trigger": "zetxil"})
    folder = lab.training / "mabel"
    (folder / "mabel_LoRA_000000900.safetensors").write_bytes(b"x")
    (folder / "mabel-backup.safetensors").write_bytes(b"x")
    got = lab.workbench.plan_job_action(lab.done_job, "start")
    assert got["from_step"] == 900


def test_a_stray_file_does_not_block_a_save_and_stop(lab, grant):
    grant("train_stop")
    lab.running("j1", step=612, last_save=500)
    (lab.training / "mabel" / STRAYS[0]).write_bytes(b"x")
    assert lab.run(lab.plan_action("stop"))["state"] == "complete"


@pytest.mark.parametrize("before", [None, b"x"])
@pytest.mark.parametrize("after", [None, b"other"])
@pytest.mark.parametrize("job", ["mabel", "new"])
def test_the_optimizer_belongs_to_the_plan(lab, grant, before, after, job):
    """The trainer loads it apart from the weights, even when there are no weights."""
    grant("train_start")
    if job == "new":
        lab.job("j2", name="new")
    handle = lab.workbench.job_handle("j2" if job == "new" else "j1")
    path = lab.training / job / "optimizer.pt"
    path.parent.mkdir(exist_ok=True)

    def put(content):
        path.unlink(missing_ok=True)
        if content is not None:
            path.write_bytes(content)

    put(before)
    plan = lab.plan_action("start", handle)
    put(after)
    if before == after:
        assert lab.run(plan)["state"] == "complete"
        return
    with pytest.raises(Problem, match="changed"):
        lab.workbench.run_experiment(plan)
    assert lab.fake.acts == []


# -- what every action refuses


def test_an_edit_after_the_plan_is_refused(lab, grant):
    grant("train_start")
    plan = lab.plan_action("start")
    lab.edit_config("j1", "train.steps", 9000)
    with pytest.raises(Problem, match="changed"):
        lab.workbench.run_experiment(plan)
    assert lab.fake.acts == []


@pytest.mark.parametrize("change", [{"name": "other"}, {"gpu_ids": "1"}])
@pytest.mark.parametrize("action", ["save_now", "sample_now", "stop"])
def test_a_changed_running_job_is_refused(lab, grant, action, change):
    grant("train_save", "train_stop")
    lab.running("j1", step=612, last_save=500)
    plan = lab.plan_action(action)
    lab.set("j1", **change)
    with pytest.raises(Problem, match="changed"):
        lab.workbench.run_experiment(plan)
    assert lab.fake.acts == []


def test_a_restarted_job_is_not_the_one_that_was_planned(lab, grant):
    grant("train_stop")
    lab.running("j1", step=612, last_save=500)
    plan = lab.plan_action("stop")
    lab.set("j1", pid=lab.process().pid)
    with pytest.raises(Problem, match="changed"):
        lab.workbench.run_experiment(plan)
    assert lab.fake.acts == []


def test_a_job_that_is_gone_is_refused(lab, grant):
    grant("train_start")
    plan = lab.plan_action("start")
    del lab.fake.jobs["j1"]
    with pytest.raises(Problem, match="no longer"):
        lab.workbench.run_experiment(plan)
    assert lab.fake.acts == []


@pytest.mark.parametrize("action", ["save_now", "sample_now", "stop"])
@pytest.mark.parametrize("state", ["stopped", "completed", "queued", "error"])
def test_only_a_running_job_can_be_saved_sampled_or_stopped(lab, action, state):
    """A stop would send a signal to an old process number, and a flag would wait for the next
    start."""
    lab.set("j1", status=state, pid=os.getpid())
    with pytest.raises(Problem, match="not running"):
        lab.workbench.plan_job_action(lab.done_job, action)


@pytest.mark.parametrize("action", ["save_now", "sample_now", "stop"])
def test_a_job_whose_process_is_gone_gets_no_request(lab, grant, action):
    grant("train_save", "train_stop")
    lab.running("j1", step=612, last_save=500)
    plan = lab.plan_action(action)
    process = lab.fake.trainers["j1"].process
    process.kill()
    process.wait()
    with pytest.raises(Problem, match="process"):
        lab.workbench.run_experiment(plan)
    assert lab.fake.acts == []


def test_a_job_that_ended_after_the_plan_gets_no_stop(lab, grant):
    grant("train_stop")
    lab.running("j1", step=612, last_save=500)
    plan = lab.plan_action("stop")
    lab.set("j1", status="completed")
    with pytest.raises(Problem, match="not running"):
        lab.workbench.run_experiment(plan)
    assert lab.fake.acts == []


@pytest.mark.parametrize("action", ["start", "stop"])
def test_only_trainings_are_acted_on(lab, action):
    lab.set("j1", job_type="caption")
    with pytest.raises(Problem, match="not a training"):
        lab.workbench.plan_job_action(lab.done_job, action)


# -- save now and sample now


def test_save_now_waits_for_the_whole_save(lab, grant):
    grant("train_save")
    lab.running("j1", step=612, last_save=500)
    done = lab.run(lab.plan_action("save_now"))
    assert done["state"] == "complete" and done["result"]["saved_step"] == 612
    assert lab.fake.acts == ["/api/jobs/j1/save_now"]
    folder = lab.training / "mabel"
    assert (folder / "optimizer.pt").read_bytes() == b"all of it"
    assert lab.fake.jobs["j1"]["info"] == "Training"


def test_a_save_that_does_not_come_is_partial_after_ten_minutes(lab, grant):
    grant("train_save")
    lab.running("j1", step=612, last_save=500, saves=False)
    assert lab.run(lab.plan_action("save_now"))["state"] == "partial"
    assert 600 <= lab.now < 610


def test_a_scheduled_save_is_not_the_one_that_was_asked_for(lab, grant):
    """The request would still wait in the row, and act at the next start of the job."""
    grant("train_stop")
    lab.running("j1", step=612, last_save=500, saves=False)
    plan = lab.plan_action("stop")
    path = lab.training / "mabel" / "mabel_000000600.safetensors"
    lab.fake.on_act = lambda _: path.write_bytes(b"scheduled")
    assert lab.run(plan)["state"] == "partial"
    assert lab.fake.acts == ["/api/jobs/j1/save_now"]


def test_a_save_that_deletes_an_old_checkpoint_says_so(lab):
    lab.running("j1", step=612, last_save=500)
    got = lab.workbench.plan_job_action(lab.done_job, "save_now")
    assert got["warnings"] == []
    (lab.training / "mabel" / "mabel_000000250.safetensors").write_bytes(b"x")
    for action in ("save_now", "stop"):
        got = lab.workbench.plan_job_action(lab.done_job, action)
        assert any("deletes" in w for w in got["warnings"])
    got = lab.workbench.plan_job_action(lab.done_job, "stop", save_first=False)
    assert got["warnings"] == []


def test_sample_now_is_complete_when_the_trainer_took_it(lab, grant):
    grant("train_save")
    lab.running("j1", step=612, last_save=500)
    assert lab.run(lab.plan_action("sample_now"))["state"] == "complete"
    assert lab.fake.acts == ["/api/jobs/j1/sample_now"]


def test_samples_that_do_not_come_are_partial(lab, grant):
    grant("train_save")
    lab.running("j1", step=612, last_save=500, samples=False)
    assert lab.run(lab.plan_action("sample_now"))["state"] == "partial"


# -- stop


def test_stop_saves_first(lab, grant):
    grant("train_stop")
    lab.running("j1", step=612, last_save=500)
    done = lab.run(lab.plan_action("stop"))
    assert done["state"] == "complete" and done["result"]["saved_step"] == 612
    assert lab.fake.acts == ["/api/jobs/j1/save_now", "/api/jobs/j1/stop"]
    assert lab.fake.cut_off == []  # the optimizer is written after the weights


def after_the_save(lab, change):
    """Do this once the save is confirmed, right before the stop would go."""
    save = lab.workbench._do_save

    def saved(*args):
        save(*args)
        change()

    lab.workbench._do_save = saved


@pytest.mark.parametrize(
    "change, said",
    [
        (lambda lab: lab.edit_config("j1", "train.steps", 9000), "changed"),
        (lambda lab: lab.set("j1", gpu_ids="1"), "changed"),
        (lambda lab: lab.set("j1", pid=lab.process().pid), "changed"),
        (lambda lab: lab.set("j1", status="completed"), "not running"),
        (lambda lab: lab.set("j1", info="Saving model"), "writing a checkpoint"),
    ],
)
def test_a_job_that_changed_by_the_end_of_its_save_is_not_stopped(
    lab, grant, change, said
):
    grant("train_stop")
    lab.running("j1", step=612, last_save=500)
    plan = lab.plan_action("stop")
    after_the_save(lab, lambda: change(lab))
    done = lab.run(plan)
    assert done["state"] == "partial" and said in done["detail"]
    assert "not stopped" in done["detail"] and done["result"]["saved_step"] == 612
    assert lab.fake.acts == ["/api/jobs/j1/save_now"]


def test_an_edit_during_the_wait_for_the_save_prevents_the_stop(lab, grant):
    grant("train_stop")
    lab.running("j1", step=612, last_save=500)
    plan = lab.plan_action("stop")
    lab.fake.on_act = lambda path: lab.edit_config("j1", "train.steps", 9000)
    done = lab.run(plan)
    assert done["state"] == "partial" and done["result"]["saved_step"] == 612
    assert lab.fake.acts == ["/api/jobs/j1/save_now"]


def test_no_save_means_no_stop(lab, grant):
    grant("train_stop")
    lab.running("j1", step=612, last_save=500, saves=False)
    done = lab.run(lab.plan_action("stop"))
    assert done["state"] == "partial" and "not stopped" in done["detail"]
    assert lab.fake.acts == ["/api/jobs/j1/save_now"]


@pytest.mark.parametrize("optimizer", ["refused", "cut", "lost_at_end"])
@pytest.mark.parametrize("action", ["stop", "save_now"])
def test_a_failed_optimizer_write_is_no_save(lab, grant, action, optimizer):
    """The trainer logs it and trains on. A cut write leaves a new file that looks finished."""
    grant("train_stop", "train_save")
    lab.running("j1", step=612, last_save=500, optimizer=optimizer)
    done = lab.run(lab.plan_action(action))
    assert (lab.training / "mabel" / "mabel_000000612.safetensors").exists()
    assert (
        done["state"] == "partial" and "could not save its optimizer" in done["detail"]
    )
    assert lab.fake.acts == ["/api/jobs/j1/save_now"]
    assert lab.now < 60  # the log is clear, so nothing is left to wait for


@pytest.mark.parametrize("optimizer", ["claimed", "empty", "silent"])
def test_the_file_and_the_log_must_both_confirm_the_optimizer(lab, grant, optimizer):
    grant("train_stop")
    lab.running("j1", step=612, last_save=500, optimizer=optimizer)
    done = lab.run(lab.plan_action("stop"))
    assert done["state"] == "partial" and "optimizer" in done["detail"]
    assert lab.fake.acts == ["/api/jobs/j1/save_now"] and lab.now >= 600


def add_to_log(lab, text: str):
    with (lab.training / "mabel" / "log.txt").open("a", encoding="utf-8") as file:
        file.write(text)


def test_the_optimizer_of_another_save_confirms_nothing(lab, grant):
    """A scheduled save can log its end after the request was sent."""
    grant("train_stop")
    lab.running("j1", step=612, last_save=500, optimizer="silent")
    add_to_log(lab, "Saving at step 612\nSaved optimizer to /old/optimizer.pt\n")
    plan = lab.plan_action("stop")
    late = "Saving at step 600\nSaved optimizer to /invented/optimizer.pt\n"
    lab.fake.on_act = lambda path: add_to_log(lab, late)
    assert lab.run(plan)["state"] == "partial"
    assert lab.fake.acts == ["/api/jobs/j1/save_now"]


def test_a_failure_of_another_save_blocks_the_stop_too(lab, grant):
    """Wherever it stands: the trainer has one optimizer.pt for all saves."""
    grant("train_stop")
    lab.running("j1", step=612, last_save=500)
    plan = lab.plan_action("stop")
    late = "Saving at step 600\nCould not save optimizer\n"
    lab.fake.on_act = lambda path: add_to_log(lab, late)
    assert lab.run(plan)["state"] == "partial"
    assert lab.fake.acts == ["/api/jobs/j1/save_now"]


def test_a_failure_before_the_request_does_not_count(lab, grant):
    grant("train_stop")
    lab.running("j1", step=612, last_save=500)
    add_to_log(lab, "Saving at step 612\nCould not save optimizer\n")
    assert lab.run(lab.plan_action("stop"))["state"] == "complete"


@pytest.mark.parametrize("size", [0, 6 * 1024**2])
def test_a_save_is_confirmed_beside_any_length_of_log(lab, grant, size):
    """The UI cuts a first read to 5 MiB, but the offset still counts the whole file."""
    grant("train_stop")
    lab.running("j1", step=612, last_save=500)
    log = lab.training / "mabel" / "log.txt"
    if size:
        log.write_text("é step\n" * (size // 8), "utf-8")
    else:
        log.unlink()
    assert lab.run(lab.plan_action("stop"))["state"] == "complete"


@pytest.mark.parametrize("when", ["before", "after"])
def test_a_log_that_cannot_be_read(lab, grant, when):
    """Before the request nothing is sent. After it, one failed read is only a delay."""
    grant("train_stop")
    lab.running("j1", step=612, last_save=500)
    plan, read, failed = lab.plan_action("stop"), lab.client.read, []

    def broken(path, **params):
        if path.endswith("/log") and not failed:
            if when == "before" or lab.fake.acts:
                failed.append(path)
                return {"log": "Error reading log file", "offset": 0, "reset": True}
        return read(path, **params)

    lab.client.read = broken
    done = lab.run(plan)
    assert failed and done["state"] == ("failed" if when == "before" else "complete")
    assert len(lab.fake.acts) == (0 if when == "before" else 2)


def test_a_job_that_ends_while_it_should_save_is_not_stopped(lab, grant):
    grant("train_stop")
    lab.running("j1", step=612, last_save=500, saves=False)
    plan = lab.plan_action("stop")
    lab.fake.on_act = lambda path: lab.set("j1", status="completed")
    done = lab.run(plan)
    assert done["state"] == "partial" and "ended" in done["detail"]
    assert lab.fake.acts == ["/api/jobs/j1/save_now"] and lab.now < 10


def test_a_failed_read_does_not_end_the_wait(lab, grant):
    grant("train_stop")
    lab.running("j1", step=612, last_save=500)
    plan, read, failures = lab.plan_action("stop"), lab.client.job, []

    def job(job_id):
        if lab.fake.acts and len(failures) < 2:
            failures.append(1)
            raise Problem("The connection was lost.")
        return read(job_id)

    lab.client.job = job
    assert lab.run(plan)["state"] == "complete" and len(failures) == 2


def test_a_stop_without_saving_names_the_loss(lab):
    lab.running("j1", step=612, last_save=500)
    got = lab.workbench.plan_job_action(lab.done_job, "stop", save_first=False)
    assert got["steps_lost"] == 112


def test_without_any_checkpoint_everything_is_lost(lab):
    lab.running("j1", step=112, last_save=None)
    got = lab.workbench.plan_job_action(lab.done_job, "stop", save_first=False)
    assert got["steps_lost"] == 112


def test_a_stop_without_saving_only_stops(lab, grant):
    grant("train_stop")
    lab.running("j1", step=612, last_save=500)
    assert lab.run(lab.plan_action("stop", save_first=False))["state"] == "complete"
    assert lab.fake.acts == ["/api/jobs/j1/stop"]


def test_a_save_in_progress_is_not_cut_off(lab, grant):
    """A signal in the middle would leave half a checkpoint, and the job resumes from it."""
    grant("train_stop")
    lab.running("j1", step=612, last_save=500)
    plan = lab.plan_action("stop", save_first=False)
    lab.set("j1", info="Saving model")
    done = lab.run(plan)
    assert done["state"] == "busy" and lab.fake.acts == []
    lab.set("j1", info="Training")
    assert lab.run(plan)["state"] == "complete"


def test_an_uncertain_folder_cannot_confirm_a_save(lab):
    lab.running("j1", step=612, last_save=500)
    lab.misplace("j1", {"training_folder": "output"}, None)
    for action in ("stop", "save_now"):
        with pytest.raises(Problem, match="folder"):
            lab.workbench.plan_job_action(lab.done_job, action)
    got = lab.workbench.plan_job_action(lab.done_job, "stop", save_first=False)
    assert got["steps_lost"] is None and got["warnings"]


def test_a_stop_is_complete_only_when_the_process_is_gone(lab, grant):
    grant("train_stop")
    lab.running("j1", step=612, last_save=500, lingers=True)
    done = lab.run(lab.plan_action("stop"))
    assert done["state"] == "partial" and "process" in done["detail"]


def test_a_lingering_process_is_waited_for_ninety_seconds(lab, grant):
    grant("train_stop")
    lab.running("j1", step=612, last_save=500, lingers=True)
    lab.run(lab.plan_action("stop", save_first=False))
    assert 90 <= lab.now < 95


def test_a_lost_stop_after_a_save_is_unknown(lab, grant):
    grant("train_stop")
    lab.running("j1", step=612, last_save=500)
    plan = lab.plan_action("stop")
    lab.fake.on_act = lambda path: (
        lab.fake.fail_next("timeout") if path.endswith("stop") else None
    )
    done = lab.run(plan)
    assert done["state"] == lab.run(plan)["state"] == "unknown"
    assert [r["outcome"] for r in done["requests"]] == ["confirmed", "unknown"]
    assert lab.fake.acts == ["/api/jobs/j1/save_now", "/api/jobs/j1/stop"]


# -- create


def test_a_new_job_is_created_once_and_not_started(lab, grant):
    grant("train_create", "train_start")
    plan = lab.plan_new(name="fresh", from_job=lab.done_job)["plan_id"]
    first = lab.run(plan)
    assert first["state"] == lab.run(plan)["state"] == "complete"
    assert lab.fake.acts == ["/api/jobs"]
    [row] = [j for j in lab.fake.jobs.values() if j["name"] == "fresh"]
    assert row["status"] == "stopped"
    assert json.loads(row["job_config"]) == lab.stored(plan)["config"]
    assert first["result"]["job"] == lab.workbench.job_handle(row["id"])


def test_a_name_taken_after_the_plan_is_refused(lab, grant):
    grant("train_create")
    plan = lab.plan_new(from_job=lab.done_job)["plan_id"]
    lab.job("j2", name="fresh")
    with pytest.raises(Problem, match="name"):
        lab.workbench.run_experiment(plan)
    assert lab.fake.acts == []


def test_a_name_taken_at_the_last_moment_is_a_refusal(lab, grant):
    grant("train_create")
    plan = lab.plan_new(from_job=lab.done_job)["plan_id"]
    lab.fake.on_act = lambda path: lab.job("j2", name="fresh")
    done = lab.run(plan)
    assert done["state"] == "failed" and "name" in done["detail"]
    assert done["requests"] == [{"request": "create", "outcome": "refused"}]


def test_a_leftover_folder_is_refused_again(lab, grant):
    grant("train_create")
    plan = lab.plan_new(from_job=lab.done_job)["plan_id"]
    (lab.training / "fresh").mkdir()
    with pytest.raises(Problem, match="already exists"):
        lab.workbench.run_experiment(plan)
    assert lab.fake.acts == []


def test_a_changed_dataset_is_refused(lab, grant):
    grant("train_create")
    plan = lab.plan_new(from_job=lab.done_job)["plan_id"]
    lab.dataset("mabel", {"four": "zetxil on a chair"})
    with pytest.raises(Problem, match="changed"):
        lab.workbench.run_experiment(plan)
    assert lab.fake.acts == []


def test_a_config_for_another_training_folder_is_refused(lab, grant):
    """The settings changed while the plan was made: the binding has the new folder already."""
    grant("train_create")
    plan = lab.plan_new(from_job=lab.done_job)["plan_id"]
    other = lab.root / "elsewhere"
    other.mkdir()
    lab.fake.settings["TRAINING_FOLDER"] = str(other)
    entry = lab.workbench.store.get("plan", plan)
    body = entry["body"]
    body["binding"] = lab.workbench.create_binding(
        "fresh", body["config"], body["binding"]["dataset"]
    )
    lab.workbench.store.put(plan, entry)
    with pytest.raises(Problem, match="changed"):
        lab.workbench.run_experiment(plan)
    assert lab.fake.acts == []


# -- the moment between the check and the request


def after_the_check(lab, change):
    """Do this between the check of a plan and the worker's first request."""
    check = lab.workbench.check_plan

    def checked(body):
        found = check(body)
        change()
        return found

    lab.workbench.check_plan = checked


@pytest.mark.parametrize(
    "change", [{"status": "completed"}, {"pid": 1}, {"info": "Saving model"}]
)
def test_the_worker_looks_again_before_it_acts(lab, grant, change):
    grant("train_stop")
    lab.running("j1", step=612, last_save=500)
    plan = lab.plan_action("stop", save_first=False)
    after_the_check(lab, lambda: lab.set("j1", **change))
    assert lab.run(plan)["state"] == "failed"
    assert lab.fake.acts == []


def test_the_worker_looks_for_the_output_folder_again(lab, grant):
    grant("train_create")
    plan = lab.plan_new(from_job=lab.done_job)["plan_id"]
    after_the_check(lab, (lab.training / "fresh").mkdir)
    done = lab.run(plan)
    assert done["state"] == "failed" and "already exists" in done["detail"]
    assert lab.fake.acts == []


@pytest.mark.parametrize("what", ["neighbor", "target"])
def test_the_worker_looks_at_the_start_again(lab, grant, what):
    grant("train_start")
    plan = lab.plan_action("start")
    changes = {
        "neighbor": lambda: lab.job("j2", name="theirs", status="queued"),
        "target": lambda: lab.edit_config("j1", "train.steps", 9000),
    }
    after_the_check(lab, changes[what])
    done = lab.run(plan)
    said = {"neighbor": "theirs", "target": "changed"}[what]
    assert done["state"] == "failed" and said in done["detail"]
    assert lab.fake.acts == []


@pytest.mark.parametrize("action", ["save_now", "sample_now", "stop"])
def test_a_job_without_a_process_number_is_still_starting(lab, action):
    """AI Toolkit could not signal it, and a flag alone would not be confirmed."""
    lab.running("j1", step=0, last_save=None)
    lab.set("j1", pid=None)
    with pytest.raises(Problem, match="starting"):
        lab.workbench.plan_job_action(lab.done_job, action)


def test_a_failed_look_after_the_first_request_says_what_is_left(lab, grant):
    grant("train_start")
    plan, read = lab.plan_action("start"), lab.client.jobs

    def jobs(*args, **kwargs):
        if lab.fake.acts:
            raise Problem("The connection was lost.")
        return read(*args, **kwargs)

    lab.client.jobs = jobs
    done = lab.run(plan)
    assert (
        done["state"] == "partial" and "did not send the queue start" in done["detail"]
    )
    assert lab.fake.acts == START[:1]
