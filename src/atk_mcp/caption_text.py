"""Captions as text: where the trigger is, which words are common, and the edits. No files."""

import re
from collections import Counter

# The trainer puts the trigger in the place of both (inject_trigger_into_prompt).
PLACEHOLDERS = ("[trigger]", "[name]")
TERMS = 20
TERM_CAPTIONS = 2  # a word of one caption is not common
PART_END = re.compile(r"[,.;:!?()\[\]\"\n\r]+")
WORD = re.compile(r"\w+(?:['’-]\w+)*")
STOP_WORDS = frozenset(
    "a an and are as at be by for from has have he her him his in into is it its of on or"
    " she that the their them there they this to was were which while who with".split()
)


def whole(phrase: str) -> str:
    """A pattern for the phrase where it is not part of a longer word."""
    before = r"(?<!\w)" if re.match(r"\w", phrase) else ""
    after = r"(?!\w)" if re.search(r"\w\Z", phrase) else ""
    return f"{before}{re.escape(phrase)}{after}"


def trigger_pattern(trigger: str | None) -> re.Pattern:
    """The trigger as a whole word, case as given, or a placeholder for it."""
    names = [whole(trigger)] if trigger else []
    return re.compile("|".join([*names, *map(re.escape, PLACEHOLDERS)]))


def trigger_counts(texts: list[str], trigger: str) -> dict:
    """Where the trigger is. The trainer looks for it as plain letters, also inside a word."""
    found, pattern = Counter(), trigger_pattern(trigger)
    for text in texts:
        hits = list(pattern.finditer(text))
        if not hits:
            inside = trigger in text
            found["only_inside_another_word" if inside else "without"] += 1
            continue
        found["with"] += 1
        found["more_than_once"] += len(hits) > 1
        found["elsewhere" if text[: hits[0].start()].strip() else "first"] += 1
    names = ("with", "without", "only_inside_another_word", "more_than_once")
    return {name: found[name] for name in (*names, "first", "elsewhere")}


def common_terms(texts: list[str], trigger: str | None) -> list[dict]:
    """The words and two-word phrases that are in the most captions, without the trigger."""
    names = [t for t in (trigger, *PLACEHOLDERS) if t]
    hidden = re.compile("|".join(map(whole, names)), re.IGNORECASE)
    found = Counter()
    for text in texts:
        terms = set()
        for part in PART_END.split(hidden.sub("\n", text)):
            words = [w.casefold() for w in WORD.findall(part)]
            terms |= set(words) - STOP_WORDS
            pairs = zip(words, words[1:], strict=False)
            terms |= {" ".join(p) for p in pairs if not STOP_WORDS & set(p)}
        found.update(terms)
    ranked = sorted(found.items(), key=lambda item: (-item[1], item[0]))
    return [
        {"term": term, "captions": count, "share": round(count / len(texts), 2)}
        for term, count in ranked[:TERMS]
        if count >= TERM_CAPTIONS
    ]


# Edits. Each gives the new text, or the same text when there is nothing to do.


def replaced(text: str, find: str, new: str) -> str:
    return re.sub(whole(find), lambda _: new, text)


def added(text: str, new: str, where: str, trigger: str | None) -> str:
    """The text with a phrase at its start, its end or after the trigger, unless it has it."""
    if re.search(whole(new), text):
        return text
    if where == "after_trigger":
        # Not in zetxil's: a phrase would cut the word in two.
        pattern = rf"(?:{trigger_pattern(trigger).pattern})(?=[\s,.;:!?]|\Z)"
        hit = re.search(pattern, text)
        if hit is None:
            return text
        rest = text[hit.end() :]
        joined = not rest.strip() or re.match(r"\s*[,.;:!?]", rest)
        return f"{text[: hit.end()]}, {new}{rest if joined else f', {rest.lstrip()}'}"
    if where == "start":
        rest = text.lstrip()
        return f"{new}, {rest}" if rest else new
    start = text.rstrip(" \t\r\n,")
    if not start:
        return new
    return f"{start}{' ' if start[-1] in '.!?' else ', '}{new}"


def removed_term(text: str, term: str) -> str:
    """The text without the phrase, and without the comma or the space it would leave."""
    pattern, at = re.compile(whole(term)), 0
    while hit := pattern.search(text, at):
        before, after = text[: hit.start()], text[hit.end() :]
        left = re.search(r"(?:\A|[,\r\n])[ \t]*\Z", before)
        comma = re.match(r"[ \t]*,[ \t]*", after)
        if left and comma:
            after = after[comma.end() :]
        elif left and re.match(r"[ \t]*(?:\Z|[\r\n.;!?])", after):
            before = re.sub(r"[ \t]*,?[ \t]*\Z", "", before)
        else:
            before = before.rstrip(" \t")
            if not before or before[-1] in "\r\n":
                after = after.lstrip(" \t")
        text, at = before + after, len(before)
    return text
