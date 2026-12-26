"""What a training left in its output folder."""

import os
import subprocess
import sys

import pytest
from aitk_fake import touch

from atk_mcp import outputs
from atk_mcp.client import Problem

# -- folder


def test_a_job_folder_is_found_even_before_it_exists(tmp_path):
    assert outputs.folder(tmp_path, "mabel v1.2") == tmp_path / "mabel v1.2"


@pytest.mark.parametrize(
    "name", ["", ".", "..", "../x", "a/b", "/tmp", "a/", "a\\b", "a\0b", None]
)
def test_a_name_that_is_not_one_folder_is_refused(tmp_path, name):
    with pytest.raises(Problem, match="name"):
        outputs.folder(tmp_path, name)
    assert outputs.shown_name(name) is None


def test_the_name_of_one_folder_is_shown_as_it_is():
    assert outputs.shown_name("mabel v1.2") == "mabel v1.2"


def test_a_linked_job_folder_is_refused(tmp_path):
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "mabel").symlink_to(tmp_path / "elsewhere")
    with pytest.raises(Problem, match="link"):
        outputs.folder(tmp_path, "mabel")


def test_a_relative_training_folder_is_refused_without_a_guess(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "output" / "mabel").mkdir(parents=True)
    with pytest.raises(Problem, match="absolute"):
        outputs.folder(outputs.Path("output"), "mabel")


def test_a_training_folder_that_is_not_here_is_not_an_empty_one(tmp_path):
    with pytest.raises(Problem, match="not found on this computer"):
        outputs.folder(tmp_path / "gone", "mabel")


# -- checkpoints


def test_checkpoints_read_the_step_and_mark_the_final_file(tmp_path):
    touch(
        tmp_path,
        "mabel_000000250.safetensors",
        "mabel_000000500.safetensors",
        "mabel.safetensors",
        "optimizer.pt",
    )
    got = outputs.checkpoints(tmp_path, "mabel")
    assert [(c.step, c.final) for c in got] == [
        (250, False),
        (500, False),
        (None, True),
    ]
    assert got[0].path == tmp_path / "mabel_000000250.safetensors" and got[0].size == 1


def test_only_the_files_of_this_job_are_checkpoints(tmp_path):
    touch(
        tmp_path,
        "mabel_v2.safetensors",
        "mabel_v2_000000250.safetensors",
        "mabel_250.safetensors",
        "mabel_refiner_000000250.safetensors",
        "CRITIC_mabel_000000250.safetensors",
        "mabel_000000250.yaml",
        "log.txt",
    )
    assert outputs.checkpoints(tmp_path, "mabel") == []


def test_the_name_is_text_and_not_a_pattern(tmp_path):
    touch(tmp_path, "mabelx1_000000250.safetensors", "mabel.1_000000250.safetensors")
    (found,) = outputs.checkpoints(tmp_path, "mabel.1")
    assert found.path.name == "mabel.1_000000250.safetensors"


def test_a_model_saved_as_two_files_gives_both(tmp_path):
    touch(
        tmp_path,
        "mabel_000000250_low_noise.safetensors",
        "mabel_000000250_high_noise.safetensors",
        "mabel_high_noise.safetensors",
        "mabel_LoRA_000000100.safetensors",
    )
    got = outputs.checkpoints(tmp_path, "mabel")
    assert [c.step for c in got] == [100, 250, 250, None]


def test_a_model_saved_as_a_folder_counts_with_its_whole_size(tmp_path):
    touch(tmp_path / "mabel_000000250" / "transformer", "a", "b")
    (found,) = outputs.checkpoints(tmp_path, "mabel")
    assert (found.step, found.size) == (250, 2)


def test_a_file_that_goes_away_while_listing_is_left_out(tmp_path):
    touch(tmp_path, "mabel_000000500.safetensors")
    (tmp_path / "mabel_000000250.safetensors").symlink_to(tmp_path / "gone")
    assert [c.step for c in outputs.checkpoints(tmp_path, "mabel")] == [500]


def test_a_missing_folder_has_no_checkpoints(tmp_path):
    assert outputs.checkpoints(tmp_path / "mabel", "mabel") == []


# -- alive


def test_a_running_process_is_alive_and_a_finished_one_is_not():
    child = subprocess.Popen([sys.executable, "-c", ""])
    child.wait()
    assert outputs.alive(os.getpid()) is True
    assert outputs.alive(child.pid) is False


@pytest.mark.parametrize("pid", [None, 0, -1, True, "12", 2**70])
def test_a_number_that_names_no_process_is_unknown(pid, monkeypatch):
    if pid != 2**70:
        monkeypatch.setattr(os, "kill", lambda *_: pytest.fail("a signal was sent"))
    assert outputs.alive(pid) is None


def test_a_process_of_another_user_is_alive(monkeypatch):
    def refuse(pid, signal):
        raise PermissionError

    monkeypatch.setattr(os, "kill", refuse)
    assert outputs.alive(12) is True


def test_windows_is_never_asked_because_that_would_end_the_process(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(os, "kill", lambda *_: pytest.fail("a signal was sent"))
    assert outputs.alive(os.getpid()) is None
