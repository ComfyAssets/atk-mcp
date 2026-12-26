"""Jobs, their progress and their checkpoints."""

import json
import os

import httpx
import pytest
from aitk_fake import touch, weights
from conftest import UNCERTAIN

from atk_mcp.client import Client, Problem
from atk_mcp.runner import Workbench

PRIVATE = ("photo of", "oldtrigger", "/invented", "invented/model")


def with_reply(lab, ending, reply):
    """The lab's workbench, but one route answers with reply."""

    def handler(request):
        return reply if request.url.path.endswith(ending) else lab.fake.handle(request)

    client = Client("http://127.0.0.1:8675", "", httpx.MockTransport(handler))
    return Workbench(client, lab.workbench.store)


# -- list_jobs


def test_a_listed_job_has_its_state_and_progress(lab):
    (item,) = lab.workbench.list_jobs()["jobs"]
    assert item == {
        "job": lab.done_job,
        "name": "mabel",
        "type": "train",
        "state": "completed",
        "gpu_ids": "0",
        "family": "flex1",
        "step": 1000,
        "total_steps": 1000,
        "process_alive": None,
        "created": "2026-01-01T00:00:01.000Z",
    }


def test_a_job_with_a_path_as_its_name_is_named_by_its_handle_only(lab):
    lab.job("j2", "collection/private-run")
    handle = lab.workbench.job_handle("j2")
    listed = lab.workbench.list_jobs()["jobs"][0]
    for item in (listed, lab.workbench.get_job(handle)):
        assert (item["job"], item["name"]) == (handle, None)
        assert "private-run" not in json.dumps(item)


def test_the_planned_steps_come_from_the_config_when_the_row_has_none(lab):
    lab.set("j1", total_steps=None)  # AI Toolkit's UI never fills it
    assert lab.workbench.list_jobs()["jobs"][0]["total_steps"] == 1000


def test_an_extended_job_shows_the_steps_of_its_config(lab):
    """The row keeps the old number when a job is extended; the trainer follows the config."""
    lab.set("j1", step=4500, total_steps=3000)
    lab.configure("j1", train={"steps": 4500})
    assert lab.workbench.list_jobs()["jobs"][0]["total_steps"] == 4500
    assert lab.workbench.get_job(lab.done_job)["total_steps"] == 4500


def test_the_row_gives_the_steps_when_the_config_has_none(lab):
    lab.set("j1", total_steps=12)  # a caption job: the number of its files
    lab.configure("j1", train={"steps": None})
    assert lab.workbench.list_jobs()["jobs"][0]["total_steps"] == 12


def test_stopped_but_still_running_is_visible(lab):
    lab.set("j1", status="stopped", pid=os.getpid())
    item = lab.workbench.list_jobs()["jobs"][0]
    assert item["state"] == "stopped" and item["process_alive"] is True


def test_jobs_come_newest_first_in_pages_that_do_not_shift(lab):
    lab.job("j2", "ada")
    lab.job("j3", "bea")
    first = lab.workbench.list_jobs(limit=2)
    assert [j["name"] for j in first["jobs"]] == ["bea", "ada"]
    lab.job("j4", "new")
    last = lab.workbench.list_jobs(limit=2, cursor=first["next_cursor"])
    assert [j["name"] for j in last["jobs"]] == ["mabel"]
    assert last["next_cursor"] is None


def test_a_last_page_that_is_full_has_no_next_one(lab):
    assert lab.workbench.list_jobs(limit=1)["next_cursor"] is None


def test_a_cursor_that_leads_nowhere_is_refused(lab):
    gone = lab.workbench.job_handle("gone")
    for cursor in (gone, "x", "job-000000000000000000000000"):
        with pytest.raises(Problem, match="without a cursor"):
            lab.workbench.list_jobs(cursor=cursor)


@pytest.mark.parametrize("config", ["", "null", "[]", '{"config": {"process": []}}'])
def test_a_job_with_an_odd_config_is_still_listed(lab, config):
    lab.set("j1", job_config=config, job_type="caption", total_steps=None)
    item = lab.workbench.list_jobs()["jobs"][0]
    assert item["family"] is item["total_steps"] is None
    assert lab.workbench.get_job(lab.done_job)["recipe"] is None


# -- get_job


def test_the_recipe_names_what_matters(lab):
    lab.configure(
        "j1",
        train={"diff_output_preservation": True, "disable_sampling": False},
        sample={"sample_every": 250, "width": 1024, "height": 768, "seed": 42},
    )
    got = lab.workbench.get_job(lab.done_job)["recipe"]
    assert got == {
        "family": "flex1",
        "steps": 1000,
        "learning_rate": 0.0001,
        "optimizer": "adamw8bit",
        "batch_size": None,
        "network": {
            "type": "lora",
            "rank": 32,
            "alpha": 32,
            "full_rank": False,
        },
        "datasets": 1,
        "resolutions": [512, 768],
        "save_every": 250,
        "max_step_saves_to_keep": 2,
        "sampling": {
            "enabled": True,
            "every": 250,
            "prompts": 1,
            "sample_steps": None,
            "guidance_scale": None,
            "width": 1024,
            "height": 768,
            "seed": 42,
            "walk_seed": None,
        },
        "preservation": {
            "diff_output_preservation": True,
            "diff_output_preservation_multiplier": None,
            "blank_prompt_preservation": False,
            "blank_prompt_preservation_multiplier": None,
            "regularization_datasets": 0,
        },
        "trigger_set": True,
    }


def test_a_full_rank_lokr_has_no_rank(lab):
    lab.configure("j1", network={"type": "lokr", "lokr_full_rank": True})
    network = lab.workbench.get_job(lab.done_job)["recipe"]["network"]
    assert network == {"type": "lokr", "rank": None, "alpha": None, "full_rank": True}


def test_older_configs_are_read_too(lab):
    lab.configure(
        "j1",
        network=None,
        trigger_word="",
        sample={"samples": None, "prompts": ["one", "two"]},
        datasets=[{"resolution": 512}, {"resolution": [512, 256], "is_reg": True}],
    )
    got = lab.workbench.get_job(lab.done_job)["recipe"]
    assert got["network"] is None and got["trigger_set"] is False
    assert got["sampling"]["prompts"] == 2 and got["resolutions"] == [256, 512]
    assert got["preservation"]["regularization_datasets"] == 1


def test_no_prompt_or_path_by_default(lab):
    lab.set("j1", info=f"Error in {lab.root}: a photo of oldtrigger")
    lab.configure("j1", model={"arch": str(lab.root)}, train={"optimizer": "/x y"})
    for got in (
        lab.workbench.get_job(lab.done_job),
        lab.workbench.list_jobs(),
        lab.workbench.list_checkpoints(lab.done_job),
    ):
        text = json.dumps(got)
        assert str(lab.root) not in text and "/x y" not in text
        assert not [word for word in PRIVATE if word in text]


def test_text_is_given_when_asked_for(lab):
    lab.set("j1", info="Training completed")
    got = lab.workbench.get_job(lab.done_job, include_text=True)["text"]
    assert got == {
        "info": "Training completed",
        "trigger_word": "oldtrigger",
        "sample_prompts": ["a photo of oldtrigger in a garden"],
        "model": "invented/model",
        "preservation_class": None,
    }


def test_a_job_that_is_gone_says_so(lab):
    handle = lab.workbench.job_handle("gone")
    for tool in (lab.workbench.get_job, lab.workbench.list_checkpoints):
        with pytest.raises(Problem, match="no longer"):
            tool(handle)


# -- the log


def test_log_events_are_counted_after_the_progress_bars_collapse(lab):
    lab.log(
        "\x1b[32mmabel: 1%| loss: nan\rmabel: 2%| loss: nan\rmabel: 3%| loss: 0.4\n"
        "Traceback (most recent call last):\n"
        "torch.OutOfMemoryError: CUDA out of memory.\n"
        "# OOM during training step, skipping batch 1/3 #\n"
        "loss is nan\n"
        "caption: nan at the ZOOM with a ROOM\r\n"
        "Saved checkpoint to /x/mabel_000000250.safetensors\n"
    )
    assert lab.workbench.get_job(lab.done_job)["log"] == {
        "tracebacks": 1,
        "out_of_memory": 2,
        "nan": 1,
        "saves": 1,
        "complete": True,
    }


def test_a_long_log_is_not_called_complete(lab):
    lab.log("x" * 99 + "\n" + ("y" * 1023 + "\n") * 5 * 1024)
    assert lab.workbench.get_job(lab.done_job)["log"]["complete"] is False


def test_a_job_that_never_ran_has_no_log_events(lab):
    lab.job("j2", "ada")
    got = lab.workbench.get_job(lab.workbench.job_handle("j2"))
    assert got["log"] is None and got["loss"] is None and got["problems"] == []


def test_a_part_that_cannot_be_read_is_null_and_named(lab):
    failed = {"log": "Error reading log file", "offset": 0, "reset": True}
    for ending, reply in (
        ("/log", httpx.Response(200, json=failed)),
        ("/log", httpx.Response(200, json=[])),
        ("/loss", httpx.Response(500)),
        ("/loss", httpx.Response(200, json={"series": {"loss/loss": {"steps": [1]}}})),
        (
            "/loss",
            httpx.Response(
                200,
                json={"series": {"loss/loss": {"steps": [1], "values": [0.5, 0.4]}}},
            ),
        ),
    ):
        got = with_reply(lab, ending, reply).get_job(lab.done_job)
        assert got[ending[1:]] is None and len(got["problems"]) == 1
        assert got["recipe"]["steps"] == 1000


# -- the loss


def test_loss_counts_missing_values(lab):
    lab.loss("loss/loss", steps=[1, 2, 3], values=[0.5, None, 0.4])
    got = lab.workbench.get_job(lab.done_job)["loss"]
    assert got["points"] == 2 and got["missing"] == 1


def test_the_loss_trend_compares_the_first_and_last_tenth(lab):
    values = [9.0, 1.0, 1.2] + [5.0] * 24 + [0.4, 0.5, 70.0]
    lab.loss("loss/loss", steps=list(range(30)), values=values)
    lab.loss("learning_rate", steps=[0], values=[0.1])
    got = lab.workbench.get_job(lab.done_job)["loss"]
    assert (got["first_tenth_median"], got["last_tenth_median"]) == (1.2, 0.5)
    assert (got["first_step"], got["last_step"]) == (0, 29)
    assert "likeness" in got["note"]


@pytest.mark.parametrize("values", [[], [None], [0.5]])
def test_too_few_points_give_no_trend(lab, values):
    lab.loss("loss/loss", steps=list(range(len(values))), values=values)
    got = lab.workbench.get_job(lab.done_job)["loss"]
    assert got["first_tenth_median"] is got["last_tenth_median"] is None


# -- list_checkpoints


def test_deleted_checkpoints_are_reported(lab):
    got = lab.workbench.list_checkpoints(lab.done_job)
    assert got["saved_steps"] == [500, 750] and got["deleted_steps"] == [250]
    assert got["checkpoints"] == [
        {
            "file": "mabel_000000500.safetensors",
            "step": 500,
            "final": False,
            "size_bytes": 1,
        },
        {
            "file": "mabel_000000750.safetensors",
            "step": 750,
            "final": False,
            "size_bytes": 1,
        },
        {"file": "mabel.safetensors", "step": None, "final": True, "size_bytes": 1},
    ]
    assert got["log_complete"] is True and got["problems"] == []


def test_the_final_file_shows_the_step_of_its_metadata(lab):
    final = lab.training / "mabel" / "mabel.safetensors"
    final.write_bytes(weights(1000))
    got = lab.workbench.list_checkpoints(lab.done_job)
    last = got["checkpoints"][-1]
    assert (last["step"], last["final"]) == (1000, True)
    assert got["saved_steps"] == [500, 750]  # the files with a step in their name
    for content in (weights(None), b"", b"no weights at all"):
        final.write_bytes(content)
        got = lab.workbench.list_checkpoints(lab.done_job)
        assert got["checkpoints"][-1]["step"] is None


def test_a_step_saved_by_an_earlier_run_and_removed_now_is_deleted(lab):
    lab.log("Removing old save: /x/mabel_000000100_high_noise.safetensors\n")
    assert lab.workbench.list_checkpoints(lab.done_job)["deleted_steps"] == [100]


def test_the_step_is_known_when_the_log_names_another_file(lab):
    lab.log("Saving at step 300\nSaved checkpoint to /x/learnable_snr.json\n")
    assert lab.workbench.list_checkpoints(lab.done_job)["deleted_steps"] == [300]


def test_colour_codes_do_not_hide_a_step(lab):
    lab.log("\x1b[32mSaved checkpoint to /x/mabel_000000300.safetensors\x1b[0m\n")
    assert lab.workbench.list_checkpoints(lab.done_job)["deleted_steps"] == [300]


def test_a_save_that_did_not_finish_is_not_called_deleted(lab):
    lab.log("Saving at step 900\nTraceback (most recent call last):\n")
    assert lab.workbench.list_checkpoints(lab.done_job)["deleted_steps"] == []


def test_without_a_log_the_deleted_steps_are_unknown(lab):
    (lab.training / "mabel" / "log.txt").unlink()
    got = lab.workbench.list_checkpoints(lab.done_job)
    assert got["saved_steps"] == [500, 750] and got["deleted_steps"] is None
    assert got["log_complete"] is None and "log" in got["problems"][0]


@pytest.mark.parametrize("process, name", UNCERTAIN)
def test_an_uncertain_location_gives_no_deleted_steps(lab, process, name):
    lab.misplace("j1", process, name)
    got = lab.workbench.list_checkpoints(lab.done_job)
    assert got["deleted_steps"] is None and "elsewhere" in got["problems"][0]
    assert "/invented" not in json.dumps(got)


@pytest.mark.parametrize("name", [None, "mabel"])
def test_a_process_name_that_changes_nothing_is_fine(lab, name):
    lab.configure("j1", name=name)
    got = lab.workbench.list_checkpoints(lab.done_job)
    assert got["deleted_steps"] == [250] and got["problems"] == []


@pytest.mark.parametrize("name", ["mabel_2", "demo_1735132000"])
def test_a_number_at_the_end_of_a_job_name_is_not_a_step(lab, name):
    lab.job("j2", name)
    touch(lab.training / name, f"{name}.safetensors", f"{name}_000000500.safetensors")
    lab.log(
        f"Saving at step 250\nSaved checkpoint to /x/{name}_000000250.safetensors\n"
        f"Removing old save: /x/{name}_000000250.safetensors\n"
        f"Saved checkpoint to /x/{name}.safetensors\n",
        "j2",
    )
    got = lab.workbench.list_checkpoints(lab.workbench.job_handle("j2"))
    assert got["saved_steps"] == [500] and got["deleted_steps"] == [250]


def test_only_a_step_as_the_trainer_writes_it_counts(lab):
    lab.log(
        "Removing old save: /x/mabel_0000000250.safetensors\n"
        "Removing old save: /x/mabel_v2_000000250.safetensors\n"
        "Saving at step 300\nSaved checkpoint to /x/mabel_ip_000000300.safetensors\n"
    )
    assert lab.workbench.list_checkpoints(lab.done_job)["deleted_steps"] == []


def test_a_relative_training_folder_is_refused(lab):
    lab.fake.settings["TRAINING_FOLDER"] = "output"
    with pytest.raises(Problem, match="absolute"):
        lab.workbench.list_checkpoints(lab.done_job)


def test_looking_acts_on_nothing(lab):
    lab.workbench.list_jobs()
    lab.workbench.get_job(lab.done_job, include_text=True)
    lab.workbench.list_checkpoints(lab.done_job)
    assert lab.fake.acts == []
