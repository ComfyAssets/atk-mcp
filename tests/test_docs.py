"""The documentation says what the code does: names, links and install commands."""

import re
from pathlib import Path

import pytest

from atk_mcp import grants
from atk_mcp.server import TOOLS

ROOT = Path(__file__).resolve().parents[1]
PAGES = ("README.md", *(f"docs/{n}.md" for n in ("install", "clients", "reference")))
PAGES += ("docs/verification.md",)
# Never called, whatever is granted (constraints of the project).
NEVER = (
    *("/kill", "/delete", "/mark_stopped", "/api/queue/<gpu>/stop"),
    *("/api/files/delete", "/api/img/delete", "POST /api/settings"),
)


def text(page: str) -> str:
    return (ROOT / page).read_text("utf-8")


def anchors(page: str) -> set[str]:
    """The names that GitHub gives to a page's headings."""
    titles = re.findall(r"^#+ (.+)$", text(page), re.M)
    return {re.sub(r"[^\w\- ]", "", t.lower()).replace(" ", "-") for t in titles}


def test_reference_lists_every_tool_and_grant():
    reference = text("docs/reference.md")
    assert [t for t in TOOLS if f"`{t}`" not in reference] == []
    assert [g for g in grants.NAMES if f"`{g}`" not in reference] == []


def test_only_run_experiment_acts():
    assert [n for n, kind in TOOLS.items() if not kind.read_only] == ["run_experiment"]


def test_the_reference_names_the_routes_that_are_never_called():
    reference = text("docs/reference.md")
    assert [route for route in NEVER if f"`{route}`" not in reference] == []


def test_every_setting_is_explained():
    settings = re.findall(r"^(ATK_\w+)=", text(".env.example"), re.M)
    assert settings
    assert [s for s in settings if f"`{s}`" not in text("docs/install.md")] == []


@pytest.mark.parametrize("page", PAGES)
def test_links_between_pages_work(page):
    for link in re.findall(r"\]\((?!https?:)([^)]+)\)", text(page)):
        name, _, anchor = link.partition("#")
        target = (ROOT / page).parent / name if name else ROOT / page
        assert target.is_file(), link
        if anchor:
            found = anchors(target.resolve().relative_to(ROOT).as_posix())
            assert anchor in found, link


@pytest.mark.parametrize("page", ["README.md", "docs/install.md"])
def test_install_commands_never_use_the_public_index(page):
    """Somebody else could take the name there. <commit> stands until the release fills it in."""
    blocks = re.findall(r"^```sh\n(.*?)^```$", text(page), re.M | re.S)
    lines = [
        line
        for line in "".join(blocks).splitlines()
        if re.match(r"uv tool install|pipx install|uvx ", line)
    ]
    assert lines
    for line in lines:
        assert re.search(r"atk-mcp@(<commit>|[0-9a-f]{40})\"|\.whl\"", line), line
