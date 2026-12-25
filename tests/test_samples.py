"""view_samples: which pictures are shown, what is said about them, and what is never read."""

import io
import json
import os

import pytest
from aitk_fake import touch
from conftest import UNCERTAIN, picture
from mcp import Client as McpClient
from PIL import Image

from atk_mcp import samples, server
from atk_mcp.client import Problem


def view(lab, **choice):
    return lab.workbench.view_samples(lab.long_job, **choice)


def opened(pictures) -> Image.Image:
    assert len(pictures) == 1
    found = Image.open(io.BytesIO(pictures[0]))
    assert found.format == "PNG"
    return found


def near(color, wanted) -> bool:
    return all(abs(a - b) < 12 for a, b in zip(color, wanted, strict=True))


def colors(pictures) -> set:
    """The strong colors of a grid, coarse enough to survive JPEG."""
    found = opened(pictures)
    counted = found.getcolors(found.width * found.height)
    named = {"red": (255, 0, 0), "lime": (0, 255, 0), "blue": (0, 0, 255)}
    return {
        name
        for name, value in named.items()
        if sum(n for n, c in counted if near(c, value)) > 500
    }


# -- index


def test_index_reads_step_and_prompt(tmp_path):
    touch(
        tmp_path,
        "1766700000000__000000250_1.jpg",
        "1766700000000__000000250_1.txt",
        "note.jpg",
    )
    got = samples.index(tmp_path)
    assert list(got) == [250] and list(got[250]) == [1]


def test_index_is_in_order_and_takes_every_still_format(tmp_path):
    touch(
        tmp_path,
        "3__000000500_10.png",
        "3__000000500_9.webp",
        "1__000000000_0.jpeg",
        "4__1000000000_0.jpg",
        "2__000000250_0.mp4",
        "2__000000250_0.mp3",
        "2__000000250_0.jpg.part",
        "2_000000250_0.jpg",
    )
    got = samples.index(tmp_path)
    assert [(step, list(row)) for step, row in got.items()] == [
        (0, [0]),
        (500, [9, 10]),
        (1000000000, [0]),
    ]


def test_the_newest_picture_of_a_step_wins(tmp_path):
    # compared as numbers, not as text
    names = [f"{made}__000000250_0.jpg" for made in (999, 1001, 1000)]
    touch(tmp_path, *names)
    assert samples.index(tmp_path)[250][0].name == "1001__000000250_0.jpg"


def test_an_older_picture_at_a_higher_step_is_kept_and_reported(lab):
    assert view(lab)[0]["problems"] == []
    # a new run into the same folder that has reached step 250
    for step in (0, 250):
        picture(lab.samples / f"1766800000{step:03}__{step:09}_0.jpg")
    found = samples.index(lab.samples)
    assert found[250][0].name.startswith("1766800000250")
    assert found[500][0] == lab.sample(500, 0)
    problems = view(lab)[0]["problems"]
    assert len(problems) == 1 and "earlier run" in problems[0]
    # said even when no shown pair proves it, because the other steps are offered too
    assert view(lab, steps=[3000])[0]["problems"] == problems


def test_time_is_compared_within_one_prompt_only(lab):
    lab.remove_all_samples()
    for made, step, prompt in ((5, 0, 1), (1, 0, 0), (2, 250, 0), (6, 250, 1)):
        picture(lab.samples / f"{made}__{step:09}_{prompt}.jpg")
    assert view(lab)[0]["problems"] == []


def test_index_leaves_out_links_and_folders(tmp_path):
    touch(tmp_path / "private", "photo.jpg")
    folder = tmp_path / "samples"
    (folder / "1__000000000_0.jpg").mkdir(parents=True)
    (folder / "1__000000000_1.jpg").symlink_to(tmp_path / "private" / "photo.jpg")
    assert samples.index(folder) == {}


def test_a_folder_that_does_not_exist_yet_has_no_samples(tmp_path):
    assert samples.index(tmp_path / "samples") == {}


def test_a_linked_samples_folder_is_refused(tmp_path):
    touch(tmp_path / "private", "1__000000000_0.jpg")
    (tmp_path / "samples").symlink_to(tmp_path / "private")
    with pytest.raises(Problem, match="link"):
        samples.index(tmp_path / "samples")


@pytest.mark.skipif(os.geteuid() == 0, reason="root can read everything")
def test_an_unreadable_folder_is_not_an_empty_one(tmp_path):
    folder = tmp_path / "samples"
    folder.mkdir(mode=0)
    try:
        with pytest.raises(Problem, match="cannot be read") as caught:
            samples.index(folder)
        assert str(tmp_path) not in str(caught.value)
    finally:
        folder.chmod(0o700)


# -- which cells


def test_default_grid_spans_the_run(lab):
    data, pictures = lab.workbench.view_samples(lab.long_job)
    assert data["steps"] == [0, 1000, 2000, 3000] and data["baseline_step"] == 0
    assert len(pictures) == 1
    assert data["prompts"] == [0, 1] and data["missing"] == []
    assert data["available_steps"] == list(range(0, 3001, 250))
    assert data["available_prompts"] == [0, 1]
    assert data["note"] == (
        "Same prompt number at each step. This shows change during training, not which"
        " checkpoint is best at full quality."
    )


def test_the_default_is_the_first_four_prompts(lab):
    assert lab.long_job
    for prompt in range(2, 7):
        picture(lab.sample(1000, prompt))
    assert view(lab)[0]["prompts"] == [0, 1, 2, 3]


def test_a_short_run_shows_each_step_once(lab):
    lab.remove_all_samples()
    for step in (250, 500):
        picture(lab.sample(step, 0))
    data = view(lab)[0]
    assert data["steps"] == [250, 500] and data["baseline_step"] is None


def test_steps_and_prompts_can_be_chosen(lab):
    data = view(lab, steps=[500, 250, 500], prompts=[1])[0]
    assert (data["steps"], data["prompts"]) == ([250, 500], [1])
    assert data["baseline_step"] is None  # step 0 exists but is not shown


@pytest.mark.parametrize("lost", ["absent", "damaged"])
def test_a_baseline_that_was_not_drawn_is_not_claimed(lab, lost):
    if lost == "absent":
        lab.remove_sample(step=0, prompt=1)
    else:
        assert lab.long_job
        lab.sample(0, 1).write_bytes(b"garbage")
    data = view(lab, prompts=[1])[0]
    assert data["steps"][0] == 0 and data["baseline_step"] is None
    assert view(lab)[0]["baseline_step"] == 0  # prompt 0 has its picture


@pytest.mark.parametrize("process, name", UNCERTAIN)
def test_an_uncertain_location_is_said(lab, process, name):
    assert lab.long_job
    lab.misplace("j9", process, name)
    data, pictures = view(lab)
    assert len(pictures) == 1
    assert len(data["problems"]) == 1 and "elsewhere" in data["problems"][0]
    assert "/invented" not in json.dumps(data)
    for path in lab.samples.iterdir():  # neither damaged nor absent ones prove anything
        path.write_bytes(b"garbage")
    with pytest.raises(Problem, match="no still pictures.*elsewhere"):
        view(lab)
    lab.remove_all_samples()
    with pytest.raises(Problem, match="no still pictures.*elsewhere"):
        view(lab)


def test_a_step_or_prompt_without_samples_is_refused(lab):
    with pytest.raises(Problem, match="steps: 123.*available_steps"):
        view(lab, steps=[0, 123])
    with pytest.raises(Problem, match="prompts: 7.*available_prompts"):
        view(lab, prompts=[7])


def test_at_most_24_cells(lab):
    steps = list(range(0, 3001, 250))
    assert len(view(lab, steps=steps[:12])[0]["steps"]) == 12
    with pytest.raises(Problem, match="24"):
        view(lab, steps=steps)


def test_a_missing_cell_is_a_gap(lab):
    lab.remove_sample(step=1000, prompt=1)
    assert [1000, 1] in lab.workbench.view_samples(lab.long_job)[0]["missing"]


@pytest.mark.parametrize("break_samples", ["remove_all_samples", "samples_as_video"])
def test_no_usable_samples_says_so(lab, break_samples):
    getattr(lab, break_samples)()
    with pytest.raises(Problem, match="no still pictures"):
        lab.workbench.view_samples(lab.long_job)


# -- what is read


def test_a_picture_above_the_limit_is_missing(lab):
    assert lab.long_job
    with lab.sample(1000, 0).open("r+b") as file:
        file.truncate(32 * 1024**2)
    assert view(lab)[0]["missing"] == []  # exactly at the limit; the rest is padding
    with lab.sample(1000, 0).open("r+b") as file:
        file.truncate(32 * 1024**2 + 1)
    assert view(lab)[0]["missing"] == [[1000, 0]]


def test_a_picture_with_too_many_pixels_is_missing(lab, monkeypatch):
    assert lab.long_job
    monkeypatch.setattr(samples, "PIXEL_LIMIT", 64 * 48)
    picture(lab.sample(1000, 0), size=(65, 48))
    assert view(lab)[0]["missing"] == [[1000, 0]]


@pytest.mark.parametrize("damage", ["garbage", "cut", "other format"])
def test_a_damaged_picture_is_missing(lab, damage):
    assert lab.long_job
    path = lab.sample(1000, 0)
    if damage == "other format":
        Image.new("RGB", (8, 8)).save(path, format="GIF")
    else:
        data = path.read_bytes()
        path.write_bytes(b"garbage" if damage == "garbage" else data[: len(data) // 2])
    assert view(lab)[0]["missing"] == [[1000, 0]]


@pytest.mark.parametrize("swap", ["link", "pipe", "gone"])
def test_a_file_swapped_after_the_listing_is_missing(lab, monkeypatch, swap):
    assert lab.long_job
    found = samples.index(lab.samples)
    path = found[1000][0]
    path.unlink()
    if swap == "link":
        path.symlink_to(found[0][0])
    elif swap == "pipe":
        os.mkfifo(path)  # a plain open() would wait forever
    monkeypatch.setattr(samples, "index", lambda folder: found)
    assert view(lab)[0]["missing"] == [[1000, 0]]


# -- the picture


def test_the_grid_holds_the_chosen_pictures_and_only_those(lab):
    lab.remove_all_samples()
    for step, color in ((0, "red"), (250, "lime"), (500, "blue")):
        picture(lab.sample(step, 0), color)
    assert colors(view(lab)[1]) == {"red", "lime", "blue"}
    assert colors(view(lab, steps=[0, 500])[1]) == {"red", "blue"}


def test_cells_are_at_most_384_px_and_steps_are_columns(lab):
    lab.remove_all_samples()
    for step in (0, 250):
        for prompt in (0, 1, 2):
            picture(lab.sample(step, prompt), "red", (1000, 1000))
    grid = opened(view(lab)[1])
    assert grid.width == 2 * 384
    assert 3 * 384 <= grid.height <= 3 * (384 + 40)


def test_every_grid_stays_small_enough_to_look_at(lab):
    lab.remove_all_samples()
    for number in range(24):
        picture(lab.sample(number, 0), size=(400, 400))
        picture(lab.sample(0, number), size=(400, 400))
    for choice in (
        {"steps": list(range(24)), "prompts": [0]},
        {"steps": [0], "prompts": list(range(24))},
        {"steps": [0, 1], "prompts": list(range(12))},
    ):
        grid = opened(view(lab, **choice)[1])
        assert max(grid.size) <= 2400 and min(grid.size) >= 300


def test_step_and_prompt_are_drawn_on_each_cell(lab, monkeypatch):
    drawn = []
    real = samples.ImageDraw.ImageDraw.text

    def text(self, xy, words, *args, **kwargs):
        drawn.append(words)
        return real(self, xy, words, *args, **kwargs)

    monkeypatch.setattr(samples.ImageDraw.ImageDraw, "text", text)
    lab.remove_sample(step=250, prompt=1)
    view(lab, steps=[0, 250])
    labels = [f"step {step}, prompt {prompt}" for prompt in (0, 1) for step in (0, 250)]
    assert [words for words in drawn if words.startswith("step")] == labels
    assert drawn.count("no picture") == 1


def test_a_transparent_picture_has_no_hidden_colors(lab):
    lab.remove_all_samples()
    path = lab.sample(0, 0, "png")
    Image.new("RGBA", (64, 64), (255, 0, 0, 0)).save(path)
    picture(lab.sample(0, 1), "blue")
    assert colors(view(lab)[1]) == {"blue"}


# -- the prompts


@pytest.mark.parametrize(
    "sidecars, matched", [("same", True), ("changed", False), ("none", None)]
)
def test_matched_needs_proof(lab, sidecars, matched):
    lab.prompt_files(sidecars)
    assert lab.workbench.view_samples(lab.long_job)[0]["matched"] is matched


def test_one_missing_prompt_file_leaves_matched_open(lab):
    lab.prompt_files("same")
    lab.sample(1000, 1, "txt").unlink()
    assert view(lab)[0]["matched"] is None
    assert view(lab, steps=[0, 2000])[0]["matched"] is True


def test_a_difference_counts_even_when_another_file_is_missing(lab):
    lab.prompt_files("changed")
    lab.sample(1000, 1, "txt").unlink()
    assert view(lab)[0]["matched"] is False


@pytest.mark.parametrize("lost", ["absent", "damaged"])
@pytest.mark.parametrize("sidecars, matched", [("same", None), ("changed", False)])
def test_a_cell_without_a_picture_proves_nothing(lab, lost, sidecars, matched):
    lab.prompt_files(sidecars)
    path = lab.sample(1000, 0)
    path.unlink() if lost == "absent" else path.write_bytes(b"garbage")
    assert view(lab)[0]["matched"] is matched


def test_a_difference_at_a_cell_without_a_picture_is_no_proof_either(lab):
    lab.prompt_files("changed")
    for prompt in (0, 1):
        lab.sample(2000, prompt).write_bytes(b"garbage")
    assert view(lab)[0]["matched"] is None


def test_a_linked_or_huge_prompt_file_is_not_read(lab):
    lab.prompt_files("same")
    linked, huge = lab.sample(0, 0, "txt"), lab.sample(0, 1, "txt")
    linked.unlink()
    (lab.root / "private.txt").write_text("private words", "utf-8")
    linked.symlink_to(lab.root / "private.txt")
    huge.write_text("x" * (64 * 1024 + 1), "utf-8")
    data = view(lab, steps=[0], include_text=True)[0]
    assert data["matched"] is None and data["text"]["prompt_files"] == []


def test_a_pipe_is_not_an_empty_prompt_file(lab):
    lab.prompt_files("same")
    path = lab.sample(0, 0, "txt")
    path.unlink()
    os.mkfifo(path)
    assert view(lab, steps=[0])[0]["matched"] is None


def test_prompt_text_comes_only_when_asked_for_and_paths_never(lab):
    lab.prompt_files("same")
    data = view(lab, steps=[250])[0]
    plain = json.dumps(data)
    assert "text" not in data and "red kite" not in plain and "text 0" not in plain
    data = view(lab, steps=[250], prompts=[1], include_text=True)[0]
    assert data["text"] == {
        "prompt_files": [{"step": 250, "prompt": 1, "text": "text 1"}],
        "job_prompts": [{"prompt": 1, "text": "a blue boat"}],
    }
    for text in (plain, json.dumps(data)):
        assert str(lab.root) not in text and ".jpg" not in text


# -- as a tool


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_the_tool_sends_one_png_and_checks_its_arguments(lab):
    async with McpClient(server.build(lab.workbench)) as client:
        good = {"job": lab.long_job, "steps": [0, 250]}
        result = await client.call_tool("view_samples", good)
        assert not result.is_error
        assert [part.type for part in result.content] == ["text", "image"]
        assert result.structured_content["steps"] == [0, 250]
        for bad in (
            {"job": "longrun"},
            {"steps": []},
            {"steps": [-1]},
            {"steps": ["0"]},
            {"prompts": list(range(25))},
            {"include_text": "yes"},
            {"folder": "x"},
        ):
            result = await client.call_tool("view_samples", good | bad)
            assert result.is_error, bad
            assert "Invalid tool arguments" in result.content[0].text
    assert lab.fake.acts == []
