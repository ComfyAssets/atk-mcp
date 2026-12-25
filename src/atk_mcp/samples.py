"""view_samples: a job's sample pictures side by side, by step and prompt."""

import io
import os
import re
import stat
from pathlib import Path
from typing import Annotated

from PIL import Image, ImageDraw, ImageFont
from pydantic import Field

from . import outputs
from .client import Problem
from .jobs import JobHandle, writes_to
from .recipe import process_of
from .recipe import prompts as job_prompts

# The trainer writes <milliseconds>__<step>_<prompt>.<format>, the step with zeros up to 9 digits.
NAME = re.compile(
    r"(?P<made>[0-9]+)__(?P<step>[0-9]{9,})_(?P<prompt>[0-9]+)\.(jpg|jpeg|png|webp)"
)
FORMATS = ("JPEG", "PNG", "WEBP")
CELL_LIMIT = 24
DEFAULT_STEPS = DEFAULT_PROMPTS = 4
PICTURE_LIMIT = 32 * 1024**2  # bytes of one file
PIXEL_LIMIT = 64 * 1024**2  # a small file can hold a huge picture
TEXT_LIMIT = 64 * 1024  # bytes of one prompt file
TILE, LABEL = 384, 28  # px: the largest side of a picture, and the line above it
COLUMNS = 6
SIDE = 2400  # px: the largest side of the grid
BACKGROUND, INK = "#111823", "#b9dffc"
NOTE = (
    "Same prompt number at each step. This shows change during training, not which"
    " checkpoint is best at full quality."
)
NO_PICTURES = (
    "There are no still pictures to show. The job may not have sampled yet, sampling may be"
    " off, or its samples are video, sound or text."
)
ELSEWHERE = (
    "The job's config does not confirm that the trainer writes to the folder that AI Toolkit's"
    " web UI reads. The samples of this job may be elsewhere."
)
MIXED = (
    "A picture of a higher step is older than one of a lower step. The folder may hold samples"
    " of an earlier run, so the grid may mix runs."
)

Numbers = Annotated[
    list[Annotated[int, Field(ge=0)]], Field(min_length=1, max_length=CELL_LIMIT)
]
Cell = tuple[int, int]  # step, prompt


def index(folder: Path) -> dict[int, dict[int, Path]]:
    """The sample pictures by step, then by prompt number. The newest of a cell wins."""
    newest: dict[Cell, tuple[int, Path]] = {}
    try:
        if folder.is_symlink():
            raise Problem("The job's samples folder is a link, so it is not used.")
        for path in folder.iterdir() if folder.is_dir() else ():
            match = NAME.fullmatch(path.name)
            if not match or path.is_symlink() or not path.is_file():
                continue
            cell, made = (int(match["step"]), int(match["prompt"])), int(match["made"])
            if cell not in newest or made > newest[cell][0]:
                newest[cell] = made, path
    except OSError:
        raise Problem(outputs.UNREADABLE) from None
    found: dict[int, dict[int, Path]] = {}
    for step, prompt in sorted(newest):
        found.setdefault(step, {})[prompt] = newest[step, prompt][1]
    return found


def mixes_runs(found: dict[int, dict[int, Path]]) -> bool:
    """Whether a prompt has an older picture at a higher step. found is in order of steps."""
    newest: dict[int, int] = {}
    for cells in found.values():
        for prompt, path in cells.items():
            made = int(NAME.fullmatch(path.name)["made"])
            if made < newest.get(prompt, 0):
                return True
            newest[prompt] = made
    return False


def spread(steps: list[int], limit: int) -> list[int]:
    """At most limit steps, evenly spread, with the first and the last."""
    if len(steps) <= limit:
        return steps
    return [steps[round(i * (len(steps) - 1) / (limit - 1))] for i in range(limit)]


def chosen(kind: str, wanted: list[int] | None, there: list[int]) -> list[int] | None:
    """The caller's choice in order, or None without one. Every number must exist."""
    if not wanted:
        return None
    unknown = sorted(set(wanted) - set(there))
    if unknown:
        raise Problem(
            f"There are no sample pictures for {kind}: {', '.join(map(str, unknown))}."
            f" Call without {kind} to see available_{kind}."
        )
    return sorted(set(wanted))


def read(path: Path, limit: int) -> bytes | None:
    """The file's content, or None when it is gone, not a plain file or above the limit."""
    try:
        # Not a link, and no waiting for a pipe. Windows has neither flag.
        flags = getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0) | flags)
        with open(descriptor, "rb") as file:
            about = os.fstat(descriptor)
            if not stat.S_ISREG(about.st_mode) or about.st_size > limit:
                return None
            data = file.read(limit + 1)
    except OSError:
        return None
    return data if len(data) <= limit else None


def small(path: Path | None, side: int) -> Image.Image | None:
    """The picture within side x side px, or None when it is not a usable still picture."""
    data = read(path, PICTURE_LIMIT) if path else None
    if data is None:
        return None
    try:
        with Image.open(io.BytesIO(data), formats=FORMATS) as picture:
            # Video models write animated WebP files.
            if getattr(picture, "is_animated", False):
                return None
            if picture.width * picture.height > PIXEL_LIMIT:
                return None
            picture.thumbnail((side, side))
            return picture.convert("RGBA")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return None


def grid(
    found: dict[int, dict[int, Path]], steps: list[int], prompts: list[int]
) -> tuple[bytes, list[Cell]]:
    """One PNG with a row per prompt and a column per step, and the cells without a picture.

    More steps than COLUMNS, or one step alone, wrap to further rows; every cell has a label.
    """
    cells = [(step, prompt) for prompt in prompts for step in steps]
    wraps = len(steps) == 1 or len(steps) > COLUMNS
    columns = min(len(cells), COLUMNS) if wraps else len(steps)
    rows = -(-len(cells) // columns)
    tile = min(TILE, SIDE // columns, SIDE // rows - LABEL)
    canvas = Image.new("RGB", (columns * tile, rows * (tile + LABEL)), BACKGROUND)
    draw, font = ImageDraw.Draw(canvas), ImageFont.load_default(size=14)
    missing = []
    for number, (step, prompt) in enumerate(cells):
        left, top = number % columns * tile, number // columns * (tile + LABEL)
        label = f"step {step}, prompt {prompt}"
        draw.text((left + 6, top + 6), label, font=font, fill=INK)
        picture = small(found[step].get(prompt), tile - 4)
        if picture is None:
            missing.append((step, prompt))
            draw.text((left + 6, top + LABEL + 6), "no picture", font=font, fill=INK)
            continue
        x = left + (tile - picture.width) // 2
        y = top + LABEL + (tile - picture.height) // 2
        canvas.paste(picture, (x, y), picture)
    out = io.BytesIO()
    canvas.save(out, "PNG")
    return out.getvalue(), missing


def prompt_files(
    found: dict[int, dict[int, Path]],
    steps: list[int],
    prompts: list[int],
    missing: list[Cell],
) -> dict[Cell, bytes | None]:
    """The prompt text beside each picture. None without such a file or a usable picture."""
    return {
        (step, prompt): None
        if (step, prompt) in missing
        else read(found[step][prompt].with_suffix(".txt"), TEXT_LIMIT)
        for prompt in prompts
        for step in steps
    }


def same_prompts(texts: dict[Cell, bytes | None]) -> bool | None:
    """Whether each prompt has one text at all steps. None when that is not proven."""
    known: dict[int, set[bytes]] = {}
    for (_, prompt), text in texts.items():
        if text is not None:
            known.setdefault(prompt, set()).add(text)
    if any(len(different) > 1 for different in known.values()):
        return False
    return None if None in texts.values() else True


def prompt_texts(
    row: dict, prompts: list[int], texts: dict[Cell, bytes | None]
) -> dict:
    """The user's own words, for a caller that asked for them."""
    return {
        "prompt_files": [
            {"step": step, "prompt": prompt, "text": text.decode("utf-8", "replace")}
            for (step, prompt), text in texts.items()
            if text is not None
        ],
        "job_prompts": [
            {"prompt": number, "text": text}
            for number, text in enumerate(job_prompts(process_of(row)))
            if number in prompts
        ],
    }


class Samples:
    def view_samples(
        self,
        job: JobHandle,
        steps: Numbers | None = None,
        prompts: Numbers | None = None,
        include_text: bool = False,
    ) -> tuple[dict, list[bytes]]:
        """Show a job's sample pictures in one grid: a row per prompt, a column per step; many steps wrap. Each cell has its step and prompt number, which starts at 0. Without a choice it shows four steps spread over the run and the first four prompts; the limit is 24 cells. baseline_step is 0 when at least one picture from before the training is shown, else null. missing lists [step, prompt] cells without a usable picture. problems says when the pictures may be from an earlier run or the job's samples may be in another folder. matched is true only when prompt files prove that each prompt had the same text at all shown steps, false when they differ, and null without that proof, which is usual because AI Toolkit's trainer writes no such files. It says nothing about the seed or other settings. Prompt text is private and comes only with include_text=true; job_prompts is what the job says now, which may have been edited after the sampling."""
        row = self._row(job)
        folder = outputs.folder(self.client.settings()["training"], row.get("name"))
        found = index(folder / "samples")
        problems = [] if writes_to(row, folder) else [ELSEWHERE]
        if not found:
            raise Problem(" ".join([NO_PICTURES, *problems]))
        all_steps = list(found)
        all_prompts = sorted({prompt for cells in found.values() for prompt in cells})
        steps = chosen("steps", steps, all_steps) or spread(all_steps, DEFAULT_STEPS)
        prompts = (
            chosen("prompts", prompts, all_prompts) or all_prompts[:DEFAULT_PROMPTS]
        )
        if len(steps) * len(prompts) > CELL_LIMIT:
            raise Problem(
                f"A grid has at most {CELL_LIMIT} cells, and this is {len(steps)} steps x"
                f" {len(prompts)} prompts. Choose fewer steps or prompts."
            )
        picture, missing = grid(found, steps, prompts)
        if len(missing) == len(steps) * len(prompts):
            raise Problem(" ".join([NO_PICTURES, *problems]))
        if mixes_runs(found):
            problems.append(MIXED)
        texts = prompt_files(found, steps, prompts, missing)
        baseline = any((0, prompt) not in missing for prompt in prompts)
        data = {
            "job": job,
            "name": row["name"],
            "steps": steps,
            "prompts": prompts,
            "baseline_step": 0 if 0 in steps and baseline else None,
            "missing": [list(cell) for cell in missing],
            "matched": same_prompts(texts),
            "available_steps": all_steps,
            "available_prompts": all_prompts,
            "problems": problems,
            "note": NOTE,
        }
        if include_text:
            data["text"] = prompt_texts(row, prompts, texts)
        return data, [picture]
