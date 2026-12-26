"""scripts/check_package.py: it notices a file that must not ship, and one that is missing."""

import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import check_package  # noqa: E402

INFO = "atk_mcp-0.2.0.dist-info"


def wheel(folder: Path, *extra: str, without: str = "") -> Path:
    names = [f"atk_mcp/{n}" for n in check_package.sources() if n != without]
    path = folder / "atk_mcp-0.2.0-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as archive:
        for name in [*names, f"{INFO}/METADATA", f"{INFO}/RECORD", *extra]:
            archive.writestr(name, "")
    return path


def test_the_package_alone_passes(tmp_path):
    assert check_package.problems(wheel(tmp_path)) == []


@pytest.mark.parametrize("extra", ["PLAN.md", "tests/conftest.py", "atk_mcp/notes.txt"])
def test_a_file_that_must_not_ship_is_named(tmp_path, extra):
    found = check_package.problems(wheel(tmp_path, extra))
    assert found == [f"unexpected: {extra}"]


def test_a_missing_module_is_named(tmp_path):
    found = check_package.problems(wheel(tmp_path, without="server.py"))
    assert found == ["missing: atk_mcp/server.py"]
