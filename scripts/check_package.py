"""Build the package, check what is in it and install it outside the checkout.

The wheel and the source distribution each go into a new environment with freshly resolved
dependencies; the second is therefore a rebuild from the sdist. Then the installed command serves
its tools to a real MCP client. Needs uv and the network. Everything is written to a temporary
folder.
"""

import os
import re
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "atk_mcp"
TEST = "tests/test_server.py::test_the_program_serves_its_tools_over_stdio"
# hatchling adds .gitignore, pyproject.toml and PKG-INFO by itself.
SDIST_FILES = frozenset(
    {".env.example", ".gitignore", "PKG-INFO", "README.md", "pyproject.toml"}
    | {"LICENSE", "THIRD_PARTY_NOTICES.md"}
)


def run(*command: str | Path, cwd: Path, **env: str) -> str:
    """The command's output; the whole check stops with it when the command fails."""
    done = subprocess.run(
        [str(part) for part in command],
        cwd=cwd,
        env=os.environ | env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
    )
    if done.returncode:
        raise SystemExit(f"failed: {' '.join(map(str, command))}\n{done.stdout}")
    return done.stdout


def sources() -> set[str]:
    """The package's files in git. A build also packages an untracked local file."""
    listed = run("git", "-C", PACKAGE, "ls-files", "-z", cwd=ROOT)
    return set(filter(None, listed.split("\0")))


def contents(archive: Path) -> set[str]:
    """The names of all files, without the top folder of an sdist."""
    if archive.suffix == ".whl":
        with zipfile.ZipFile(archive) as wheel:
            return {n for n in wheel.namelist() if not n.endswith("/")}
    with tarfile.open(archive) as sdist:
        return {m.name.partition("/")[2] for m in sdist if not m.isdir()}


def problems(archive: Path) -> list[str]:
    """What is in the archive and should not be, and which part of the package is missing."""
    wheel = archive.suffix == ".whl"
    prefix = "atk_mcp/" if wheel else "src/atk_mcp/"
    found, wanted = contents(archive), {prefix + name for name in sources()}
    if wheel:
        others = {n for n in found if re.match(r"atk_mcp-[^/]+\.dist-info/", n)}
    else:
        others = SDIST_FILES
    return [
        *(f"unexpected: {name}" for name in sorted(found - wanted - others)),
        *(f"missing: {name}" for name in sorted((wanted | others) - found)),
    ]


def install(archive: Path) -> str:
    place = archive.parent.parent / ("wheel" if archive.suffix == ".whl" else "sdist")
    place.mkdir()
    venv, windows = place / "venv", os.name == "nt"
    run("uv", "venv", "--python", sys.executable, venv, cwd=place)
    run("uv", "pip", "install", "--python", venv, archive, cwd=place)
    command = venv / ("Scripts/atk-mcp.exe" if windows else "bin/atk-mcp")
    shown = run(command, "--version", cwd=place).strip()
    test = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", TEST]
    out = run(*test, cwd=ROOT, ATK_MCP_COMMAND=str(command))
    return f"{archive.name}: installed, {shown}, {out.strip().splitlines()[-1]}"


def main() -> None:
    sys.stdout.reconfigure(errors="replace")
    with tempfile.TemporaryDirectory(prefix="atk-package-") as folder:
        # Resolved: macOS temporary folders sit behind a link.
        dist = Path(folder).resolve() / "dist"
        run("uv", "build", "--out-dir", dist, cwd=ROOT)
        archives = [*dist.glob("*.whl"), *dist.glob("*.tar.gz")]
        if len(archives) != 2:
            raise SystemExit("The build did not give one wheel and one sdist.")
        if found := [f"{a.name}: {p}" for a in archives for p in problems(a)]:
            raise SystemExit("\n".join(found))
        with ThreadPoolExecutor() as pool:
            for line in pool.map(install, archives):
                print(line)


if __name__ == "__main__":
    main()
