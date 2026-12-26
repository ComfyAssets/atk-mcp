"""The edits of plan_caption_edit, on text alone."""

import pytest

from atk_mcp.caption_text import added, removed_term, replaced


@pytest.mark.parametrize(
    "old, find, new, wanted",
    [
        ("a red kite, red sky", "red", "blue", "a blue kite, blue sky"),
        ("a redder Red kite", "red", "blue", "a redder Red kite"),  # words, case
        ("a red kite", "red kite", r"\1 boat", r"a \1 boat"),
        ("one, two", ",", ";", "one; two"),
        ("a (red) kite", "(red)", "blue", "a blue kite"),
    ],
)
def test_replace(old, find, new, wanted):
    assert replaced(old, find, new) == wanted


@pytest.mark.parametrize(
    "old, where, wanted",
    [
        ("zetxil in a garden", "start", "smiling, zetxil in a garden"),
        ("zetxil in a garden", "after_trigger", "zetxil, smiling, in a garden"),
        ("a photo of zetxil, red hat", "after_trigger", "a photo of zetxil, smiling, red hat"),
        ("zetxil", "after_trigger", "zetxil, smiling"),
        ("zetxil.", "after_trigger", "zetxil, smiling."),
        ("[trigger] in a garden", "after_trigger", "[trigger], smiling, in a garden"),
        ("zetxils in a garden", "after_trigger", "zetxils in a garden"),  # no trigger
        ("zetxil in a garden", "end", "zetxil in a garden, smiling"),
        ("zetxil in a garden, ", "end", "zetxil in a garden, smiling"),
        ("A garden.", "end", "A garden. smiling"),
        ("", "start", "smiling"),
        ("", "end", "smiling"),
        ("zetxil smiling", "end", "zetxil smiling"),  # it is there already
        ("zetxil, unsmiling", "end", "zetxil, unsmiling, smiling"),
    ],
)  # fmt: skip
def test_add(old, where, wanted):
    assert added(old, "smiling", where, "zetxil") == wanted


@pytest.mark.parametrize(
    "old, wanted",
    [
        ("zetxil, red hat, garden", "zetxil, garden"),
        ("red hat, zetxil", "zetxil"),
        ("zetxil, red hat", "zetxil"),
        ("zetxil, red hat.", "zetxil."),
        ("zetxil,red hat,garden", "zetxil,garden"),
        ("a man with a red hat smiling", "a man with a smiling"),
        ("red hat on a table", "on a table"),
        ("a red hat, blue sky", "a, blue sky"),
        ("red hat", ""),
        ("red hat, red hat, sky", "sky"),
        ("a red hats, Red hat", "a red hats, Red hat"),
        ("one, red hat\ntwo", "one\ntwo"),
        ("one\r\nred hat, two", "one\r\ntwo"),
    ],
)
def test_remove_term(old, wanted):
    assert removed_term(old, "red hat") == wanted
