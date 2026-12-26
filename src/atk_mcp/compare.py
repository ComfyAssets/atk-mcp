"""compare_jobs: two trainings on their own samples, prompt by prompt and step by step.

matching.py says which samples may be compared. Here they are scored in one run of the helper,
against one set of references, and the differences are summed up: always job minus compare_to.
"""

from dataclasses import dataclass, field

from . import scoring
from .client import Problem
from .config import NotSetUp, score_setup
from .datasets import DatasetHandle
from .jobs import JobHandle
from .matching import (
    Triggered,
    as_trained,
    compare_settings,
    dataset_relation,
    match_prompts,
    recipe_differences,
)
from .models import parse_model_archs
from .recipe import family, process_of, prompts, total_steps
from .samples import spread

SIDES = ("job", "compare_to")
KINDS = ("triggered", "untriggered")
CLEAR = 3  # points: a difference up to this is not called one
FEW = 5  # matched prompts
Pair = tuple[bool, float | None, float | None]  # triggered, score of job, of compare_to

ONE_SEED = "Training previews are one seed per prompt at preview settings."
IN_SAMPLE = (
    "The references are training pictures, so this says nothing about new poses."
)
LOOK = "A score is not a verdict. Look at the pictures of both jobs with view_samples."
CONFIG_ONLY = (
    "Prompts and settings are those of the configs as they are now. Changed captions or pictures"
    " in a dataset folder are not in a config, so they are not seen here."
)
FEW_PAIRS = "There are few matched prompts, so one lucky or unlucky picture can decide."
OTHER_FOLDER = (
    "The jobs trained on different folders. The references come from the folder of job, which can"
    " favour it."
)
OTHER_FOLDER_GIVEN = "The jobs trained on different folders. The references can be nearer to one of them."
UNSURE_FOLDER = "It is not certain that both jobs trained on the same folder."
OTHER_FAMILY = "The jobs have different model families, so the same seed does not give the same start."
OTHER_LAST = "The last sampled steps differ, so last against last compares trainings of different length."
LAST_LEFT_OUT = (
    "At least one job has not finished and the last sampled steps differ, so last against last does"
    " not count for the verdict."
)
NOT_FINISHED = "Not both jobs are completed. The last sampled step may not be the end."
NO_BEST = (
    "Not both jobs have a scored step whose likeness reaches the match line, so there is no best"
    " against best."
)

UNMATCHED = "No prompt of one job matches the same prompt of the other, so no pictures are compared."
OTHER_SETTINGS = (
    "The sample settings differ, so the pictures of the two jobs are not pairs. The scores are"
    " shown for each job alone."
)
NO_PAIR = "No matched pair of pictures shows a face on both sides, so nothing can be compared."
NO_CLEAR = f"Every paired difference is within {CLEAR} points. The samples show no clear difference."
NO_CLEAR_LEFT = (
    f"Every paired difference that counts is within {CLEAR} points. The samples show no clear"
    " difference."
)
NOTHING_LEFT = (
    "No pair of pictures is left that counts, so no clear difference can be shown."
)
OBSERVED = "The samples differ. better says what each job does better on average."
NEITHER = f"Some pairs differ by more than {CLEAR} points, but neither job is better on average."
ONE_DIFFERENCE = (
    " Exactly one recorded setting differs. That is still not a proven cause: there is one run of"
    " each, and changed captions or pictures are not recorded."
)


@dataclass
class Side:
    """One of the two jobs, with its sample pictures and then their scores."""

    handle: str
    row: dict
    found: scoring.Found = field(default_factory=dict)
    unused: int = 0
    problems: list[str] = field(default_factory=list)
    steps: list[int] = field(default_factory=list)
    scores: dict[scoring.Cell, float | None] = field(default_factory=dict)
    rows: list[dict] = field(default_factory=list)
    best: int | None = None

    def kinds(self) -> Triggered:
        """Of every prompt that the job has or that has a scored picture."""
        numbers = set(range(len(prompts(process_of(self.row)))))
        return scoring.triggered(
            self.row, sorted(numbers | {prompt for _, prompt in self.scores})
        )

    def last(self) -> int | None:
        return self.steps[-1] if self.steps else None

    def shown(self, families: frozenset[str]) -> dict:
        arch = family(process_of(self.row))
        return {
            "job": self.handle,
            "family": arch if arch in families else None,
            "state": self.row.get("status"),
            "total_steps": total_steps(self.row),
            "steps": self.steps,
            "steps_left_out": sorted(set(self.found) - set(self.steps)),
            "last_step": self.last(),
            "best_step": self.best,
            "problems": self.problems,
        }


# -- which steps


def some(steps: list[int], number: int) -> list[int]:
    return spread(steps, number) if number > 1 else steps[len(steps) - number :]


def fitting_both(first: scoring.Found, second: scoring.Found, limit: int) -> list:
    """The steps to score of each job: its last one, then shared ones, then the others."""
    both, shared = (first, second), sorted(set(first) & set(second))
    ends = [{max(found)} for found in both]
    if any(scoring.amount(f, list(e)) > limit for f, e in zip(both, ends, strict=True)):
        raise Problem(
            f"One call scores at most {limit} pictures of a job, and one step has more."
        )

    def fits(found, steps):
        return scoring.amount(found, list(steps)) <= limit

    for number in range(min(len(shared), limit), -1, -1):
        chosen = [end | set(some(shared, number)) for end in ends]
        if all(fits(*pair) for pair in zip(both, chosen, strict=True)):
            break
    if number < len(shared):
        return [sorted(steps) for steps in chosen]
    return [
        sorted(filled(found, steps, limit))
        for found, steps in zip(both, chosen, strict=True)
    ]


def filled(found: scoring.Found, steps: set[int], limit: int) -> set[int]:
    """These steps and as many evenly spread others of the job as fit."""
    others = sorted(set(found) - steps)
    for number in range(min(len(others), limit), 0, -1):
        more = steps | set(some(others, number))
        if scoring.amount(found, list(more)) <= limit:
            return more
    return steps


def best_step(rows: list[dict], match: float) -> int | None:
    """The step with the highest likeness that reaches the match line, the earliest of equals."""
    good = [r for r in rows if r["likeness"] is not None and r["likeness"] >= match]
    return max(good, key=lambda r: r["likeness"])["step"] if good else None


# -- pairs


def difference(pair: Pair) -> float | None:
    _, one, other = pair
    return None if None in (one, other) else round(one - other, 1) + 0.0


def pairs_at(sides: list[Side], steps: tuple[int, int], matched: dict) -> list[Pair]:
    """The matched prompts that have a scored picture in both jobs, at each job's step."""
    cells = [
        (kind, (steps[0], prompt), (steps[1], prompt))
        for prompt, kind in matched.items()
    ]
    one, other = (side.scores for side in sides)
    return [
        (kind, scoring.shown(one[a]), scoring.shown(other[b]))
        for kind, a, b in cells
        if a in one and b in other
    ]


def group(pairs: list[Pair], higher: bool) -> dict:
    """The differences of the prompts with the trigger, or of those without: there, less is better."""
    known = [d for d in map(difference, pairs) if d is not None]
    gains = [d if higher else -d for d in known]
    return {
        "pairs": len(known),
        "without_score": len(pairs) - len(known),
        "mean_difference": round(sum(known) / len(known), 1) + 0.0 if known else None,
        "wins": {
            "job": sum(gain > CLEAR for gain in gains),
            "compare_to": sum(gain < -CLEAR for gain in gains),
            "even": sum(abs(gain) <= CLEAR for gain in gains),
        },
    }


def view(pairs: list[Pair]) -> dict:
    with_trigger, without = (
        group([pair for pair in pairs if pair[0] is kind], higher=kind)
        for kind in (True, False)
    )
    means = with_trigger["mean_difference"], without["mean_difference"]
    known = None not in means
    return {
        "triggered": with_trigger,
        "untriggered": without,
        "separation_difference": round(means[0] - means[1], 1) + 0.0 if known else None,
    }


def paired(sides: list[Side], matched: dict[int, bool]) -> list[dict]:
    """For each matched prompt the difference at each step that both jobs have."""
    shared = sorted(set(sides[0].steps) & set(sides[1].steps))
    return [
        {
            "prompt": prompt,
            "triggered": kind,
            "differences": [
                {"step": step, "difference": difference(pair)}
                for step in shared
                for pair in pairs_at(sides, (step, step), {prompt: kind})
            ],
        }
        for prompt, kind in matched.items()
    ]


def last_counts(sides: list[Side]) -> bool:
    """Whether last against last is fair: two finished jobs, or the same step of both."""
    finished = all(side.row.get("status") == "completed" for side in sides)
    return finished or sides[0].last() == sides[1].last()


def summarize(sides: list[Side], matched: dict[int, bool]) -> tuple[dict, list[float]]:
    """The three comparisons, and every single difference in those that count."""
    shared = sorted(set(sides[0].steps) & set(sides[1].steps))
    course = [p for step in shared for p in pairs_at(sides, (step, step), matched)]
    summary, every = {}, list(course)
    for name, steps in (
        ("last", (sides[0].last(), sides[1].last())),
        ("best", (sides[0].best, sides[1].best)),
    ):
        if None in steps:
            summary[name] = None
            continue
        pairs = pairs_at(sides, steps, matched)
        summary[name] = {"job_step": steps[0], "compare_to_step": steps[1]}
        if name == "last":
            counts = last_counts(sides)
            reason = None if counts else LAST_LEFT_OUT
            summary[name] |= {"comparable": counts, "reason": reason}
        if name != "last" or counts:
            every += pairs
        summary[name] |= view(pairs)
    summary["same_steps"] = {"steps": shared} | view(course) if shared else None
    return summary, [d for d in map(difference, every) if d is not None]


# -- the verdict


def better(seen: dict) -> dict:
    """What each job does better on average, by more than CLEAR points."""
    gains = {
        "likeness": seen["triggered"]["mean_difference"],
        "bleed": seen["untriggered"]["mean_difference"],
        "separation": seen["separation_difference"],
    }
    known = {name: gain for name, gain in gains.items() if gain is not None}
    if "bleed" in known:
        known["bleed"] = -known["bleed"]
    return {
        "job": [name for name, gain in known.items() if gain > CLEAR],
        "compare_to": [name for name, gain in known.items() if gain < -CLEAR],
    }


def verdict(summary: dict, every: list[float], one_difference: bool) -> dict:
    """What the pairs show. No pair with two scores is no evidence, also not of equality."""
    last = summary["last"]
    left_out = last is not None and not last["comparable"]
    if not every and not (left_out and any(last[k]["pairs"] for k in KINDS)):
        return plain("not_scored", NO_PAIR)
    text = NO_CLEAR_LEFT if left_out else NO_CLEAR
    found = plain("no_clear_difference", text if every else NOTHING_LEFT)
    if any(abs(d) > CLEAR for d in every):
        sides = {
            name: better(seen)
            for name, seen in summary.items()
            if seen and seen.get("comparable", True)
        }
        leaning = any(names for side in sides.values() for names in side.values())
        found = plain("observed_difference", OBSERVED if leaning else NEITHER)
        found["better"] = sides
    if left_out:
        found["detail"] += f" {LAST_LEFT_OUT}"
    if one_difference:
        found["one_recorded_difference"] = True
        found["detail"] += ONE_DIFFERENCE
    return found


def plain(result: str, detail: str) -> dict:
    return {"result": result, "one_recorded_difference": False, "detail": detail}


def caveats(sides: list[Side], relation: str, given: bool, matched: dict) -> list[str]:
    """What limits the comparison, beside each job's own problems."""
    families = {family(process_of(side.row)) for side in sides}
    differ = OTHER_FOLDER_GIVEN if given else OTHER_FOLDER
    doubts = [
        (0 < len(matched) < FEW, FEW_PAIRS),
        (relation == "different_folders", differ),
        (relation == "unknown", UNSURE_FOLDER),
        (len(families) > 1, OTHER_FAMILY),
        (any(side.row.get("status") != "completed" for side in sides), NOT_FINISHED),
        (sides[0].last() != sides[1].last(), OTHER_LAST),
        (sides[0].scores and None in (sides[0].best, sides[1].best), NO_BEST),
    ]
    usual = [ONE_SEED, IN_SAMPLE, LOOK, CONFIG_ONLY]
    return usual + [text for applies, text in doubts if applies]


class Compare:
    def compare_jobs(
        self,
        job: JobHandle,
        compare_to: JobHandle,
        references: DatasetHandle | None = None,
    ) -> dict:
        """Compare two trainings on the samples they already made: is job better than compare_to, and on what evidence? Nothing is rendered; the faces are scored on the CPU as in score_samples, both jobs against the same training pictures, which can take minutes. The pictures are those of the dataset that job trained on, or of references, a handle from list_datasets. Only prompts with the same number and the same text are paired; each job's own trigger word may differ. A prompt with another conditioning picture is not paired. All sample settings, such as seed and size, must be equal, or there are no pairs. Every difference is job minus compare_to in points. Triggered prompts show likeness, where more is better, and untriggered ones bleed, where less is better. summary compares the last sampled steps (last), each job's step with the highest likeness that reaches the match line (best), and all steps that both have (same_steps); a win needs more than 3 points. When a job has not finished and the last steps differ, last has comparable false with the reason and does not count for the verdict. verdict.result is observed_difference, with what each job does better, no_clear_difference, unmatched, unmatched_settings or not_scored; detail explains it. recipe_differences lists the settings that differ, those with an unknown name only by count; one_recorded_difference is true when it is exactly one, and even that is not a proven cause. scored is false when the optional set-up is missing; the configs are still compared. Tell the person the verdict's detail, the caveats and each job's problems, and show both jobs' pictures with view_samples. No prompt text, trigger, name, picture or path is returned."""
        if job == compare_to:
            raise Problem("Choose two different jobs.")
        sides = [
            Side(handle, as_trained(self._row(handle))) for handle in (job, compare_to)
        ]
        families = self._families()
        reply, missing = None, None
        try:
            setup = score_setup()
        except NotSetUp as exc:
            missing = str(exc)
        else:
            reply = self._score_both(setup, sides, references)
        rows = (sides[0].row, sides[1].row)
        matched, unmatched = match_prompts(rows, (sides[0].kinds(), sides[1].kinds()))
        settings = compare_settings(rows, list(matched))
        recipes = recipe_differences(rows, families)
        relation = dataset_relation(rows)
        pairs, summary = [], None
        if missing:
            found = plain("not_scored", missing)
        elif not matched:
            found = plain("unmatched", UNMATCHED)
        elif settings:
            found = plain("unmatched_settings", OTHER_SETTINGS)
        else:
            pairs = paired(sides, matched)
            summary, every = summarize(sides, matched)
            found = verdict(
                summary, every, sum(d.get("count", 1) for d in recipes) == 1
            )
        named = list(zip(SIDES, sides, strict=True))
        return {
            "scored": reply is not None,
            "verdict": found,
            "jobs": {name: side.shown(families) for name, side in named}
            | {"dataset": relation},
            "matched": {
                "prompts": [{"prompt": n, "triggered": k} for n, k in matched.items()],
                "unmatched": unmatched,
                "settings": {"matched": not settings, "differences": settings},
            },
            "recipe_differences": recipes,
            "scores": {name: side.rows for name, side in named} if reply else None,
            "paired": pairs,
            "summary": summary,
            "references": {"dataset": references or "of job"}
            | scoring.shown_references(reply)
            if reply
            else None,
            "lines": scoring.shown_lines(reply) if reply else None,
            "caveats": caveats(sides, relation, references is not None, matched),
        }

    def _families(self) -> frozenset[str]:
        """The model families of list_models. Any other one can be the user's own word."""
        try:
            return frozenset(parse_model_archs(self.client.read("/api/model_archs")))
        except Problem:
            return frozenset()

    def _score_both(
        self, setup, sides: list[Side], references: str | None
    ) -> scoring.Reply:
        """Fill in both sides' steps and scores, from one run of the helper."""
        places = self.client.settings()
        for name, side in zip(SIDES, sides, strict=True):
            try:
                side.found, side.unused, side.problems = scoring.sampled(
                    side.row, places["training"]
                )
            except Problem as exc:
                raise Problem(f"{name}: {exc}") from None
        steps = fitting_both(sides[0].found, sides[1].found, scoring.SAMPLE_LIMIT)
        folder = (
            self._dataset_folder(references)
            if references
            else scoring.trained_on(process_of(sides[0].row), places["datasets"])
        )
        chosen = [(side.found, s) for side, s in zip(sides, steps, strict=True)]
        reply, scores = scoring.score_cells(
            setup, scoring.references_in(folder), chosen
        )
        match = scoring.shown_lines(reply)["match"]
        for side, own, cells in zip(sides, steps, scores, strict=True):
            side.steps, side.scores = own, cells
            unread = scoring.amount(side.found, own) - len(cells)
            side.problems += scoring.not_scored(side.unused + unread)
            kinds = side.kinds()
            side.rows = scoring.table(cells, own, kinds)["steps"]
            side.problems += scoring.doubts(side.row, side.rows, kinds)
            side.best = best_step(side.rows, match)
        return reply
