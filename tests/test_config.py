"""Where settings come from, and that an unrelated working directory never supplies them."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from children import child_environment

from atk_mcp import cli, config, grants
from atk_mcp.config import Problem

PROGRAM = Path(sys.executable).with_name("atk-mcp")
CHECKOUT = Path(__file__).resolve().parents[1]


@pytest.fixture
def place(tmp_path, monkeypatch):
    """An empty home and working directory, and an environment restored afterwards."""
    monkeypatch.setattr(os, "environ", os.environ.copy())
    for name in list(os.environ):
        if name.startswith("ATK_"):
            del os.environ[name]
    monkeypatch.setattr(sys, "platform", "linux")
    os.environ["XDG_CONFIG_HOME"] = str(tmp_path / "xdg")
    work = tmp_path / "work space"
    work.mkdir()
    monkeypatch.chdir(work)
    return work


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(0o600)
    return path


def user_file(text):
    return write(config.user_file(), text)


def test_a_workspace_env_grants_nothing_and_redirects_nothing(place, capsys):
    other = write(place / "other.env", "ATK_ENABLE=train_stop\n")
    write(
        place / ".env",
        f"ATK_ENABLE=train_start,train_stop\nATK_URL=http://evil.example\n"
        f"ATK_CONFIG={other}\nATK_TOKEN=x\n",
    )
    found = config.load()
    assert found.kind == "none"
    assert not [n for n in os.environ if n.startswith("ATK_")]
    out, err = capsys.readouterr()
    assert out == "" and err.count("\n") == 1 and "Ignored" in err
    assert "evil" not in err


def test_a_workspace_env_does_not_override_the_user_file(place):
    write(place / ".env", "ATK_ENABLE=train_stop\nATK_STATE=/elsewhere\n")
    user_file("ATK_ENABLE=train_save\n")
    assert config.load().kind == "user"
    assert os.environ["ATK_ENABLE"] == "train_save"
    assert "ATK_STATE" not in os.environ


def test_a_lookalike_checkout_is_still_foreign(place):
    write(place / "pyproject.toml", '[project]\nname = "atk-mcp"\n')
    write(place / "src/atk_mcp/__init__.py", "")
    write(place / ".env", "ATK_ENABLE=train_stop\n")
    assert config.load().kind == "none"


def test_an_install_nested_in_a_lookalike_checkout_is_foreign(place, monkeypatch):
    write(place / "pyproject.toml", '[project]\nname = "atk-mcp"\n')
    module = "src/project/.venv/lib/python3.13/site-packages/atk_mcp/config.py"
    monkeypatch.setattr(config, "__file__", str(write(place / module, "")))
    write(place / ".env", "ATK_ENABLE=train_stop\nATK_URL=http://127.0.0.1:99\n")
    assert config.load().kind == "none"
    assert "ATK_ENABLE" not in os.environ and "ATK_URL" not in os.environ


@pytest.mark.parametrize("name", ["atk-mcp", "other"])
def test_the_checkout_env_needs_the_running_package_and_its_name(
    place, monkeypatch, name
):
    write(place / "pyproject.toml", f'[project]\nname = "{name}"\n')
    module = write(place / "src/atk_mcp/config.py", "")
    write(place / ".env", "ATK_ENABLE=train_save\n")
    user_file("ATK_ENABLE=train_start\n")
    monkeypatch.setattr(config, "__file__", str(module))
    own = name == "atk-mcp"
    assert config.load().kind == ("checkout" if own else "user")
    assert os.environ["ATK_ENABLE"] == ("train_save" if own else "train_start")


def test_this_repository_counts_as_the_checkout():
    assert config.is_checkout(CHECKOUT)
    assert not config.is_checkout(CHECKOUT / "src")


def test_environment_then_option_then_variable_then_user_file(place):
    user_file("ATK_URL=http://127.0.0.1:1\n")
    named = write(place / "a.env", "ATK_URL=http://127.0.0.1:2\nATK_ENABLE=x\n")
    option = write(place / "b.env", "ATK_URL=http://127.0.0.1:3\nATK_ENABLE=y\n")
    clean = os.environ.copy()

    def loaded(explicit=None, **env):
        os.environ.clear()
        os.environ.update(clean, **env)
        return config.load(explicit).kind, os.environ["ATK_URL"][-1]

    assert loaded() == ("user", "1")
    assert loaded(ATK_CONFIG=str(named)) == ("variable", "2")
    assert loaded(str(option), ATK_CONFIG=str(named)) == ("option", "3")
    assert loaded(str(option), ATK_ENABLE="") == ("option", "3")
    assert os.environ["ATK_ENABLE"] == ""  # an empty variable still wins


def test_values_are_not_interpolated_and_files_do_not_chain(place):
    user_file("ATK_TOKEN='a${HOME}b'\nATK_CONFIG=/elsewhere\n")
    config.load()
    assert os.environ["ATK_TOKEN"] == "a${HOME}b"
    assert "ATK_CONFIG" not in os.environ


@pytest.mark.parametrize("how", ["option", "variable"])
def test_a_named_file_must_exist(place, how):
    user_file("ATK_ENABLE=train_save\n")
    missing = str(place / "missing.env")
    if how == "variable":
        os.environ["ATK_CONFIG"] = missing
    with pytest.raises(Problem, match="not found"):
        config.load(missing if how == "option" else None)
    assert "ATK_ENABLE" not in os.environ


@pytest.mark.parametrize("name", ["--config", "ATK_CONFIG"])
def test_a_named_file_must_be_absolute(place, name):
    """A relative one would let the working directory choose the file."""
    write(place / "config.env", "ATK_ENABLE=train_stop\n")
    if name == "ATK_CONFIG":
        os.environ[name] = "config.env"
    with pytest.raises(Problem, match=f"{name} must be an absolute path"):
        config.load("config.env" if name == "--config" else None)
    assert "ATK_ENABLE" not in os.environ


@pytest.mark.parametrize("empty", ["", "  "])
def test_an_empty_option_never_falls_back_to_another_file(place, empty):
    """--config "$UNSET" must not pick up the grants of the per-user file."""
    user_file("ATK_ENABLE=train_start\n")
    with pytest.raises(Problem, match="--config is empty"):
        config.load(empty)
    assert "ATK_ENABLE" not in os.environ


def test_the_home_folder_is_expanded(place, monkeypatch):
    os.environ.update(HOME=str(place), USERPROFILE=str(place))
    write(place / "my.env", "ATK_ENABLE=train_save\n")
    assert config.load("~/my.env").path == place / "my.env"


@pytest.mark.parametrize(
    "bad", ["ATK_URL='http://hidden", "ATK_URL http://hidden", "='hidden'"]
)
def test_a_malformed_line_applies_nothing_and_is_named_by_number(place, capsys, bad):
    path = write(place / "bad.env", f"ATK_ENABLE=train_save\n\n# note\n{bad}\nA=b\n")
    with pytest.raises(Problem, match="line 4 ") as e:
        config.load(str(path))
    assert "ATK_ENABLE" not in os.environ and "A" not in os.environ
    assert "hidden" not in str(e.value) + "".join(capsys.readouterr())


@pytest.mark.parametrize("data", [b"\xff\xfe\x00", b"ATK_URL=a\0b\n"])
def test_an_unreadable_file_is_a_problem_without_its_content(place, data):
    path = place / "bad.env"
    path.write_bytes(data)
    with pytest.raises(Problem, match="text file"):
        config.load(str(path))


def test_a_byte_order_mark_is_accepted(place):
    path = place / "bom.env"
    path.write_bytes(b"\xef\xbb\xbfATK_ENABLE=train_save\n")
    config.load(str(path))
    assert os.environ["ATK_ENABLE"] == "train_save"


def test_a_folder_is_not_a_configuration(place):
    with pytest.raises(Problem):
        config.load(str(place))


@pytest.mark.parametrize(
    "platform, env, tail",
    [
        ("linux", {"XDG_CONFIG_HOME": "relative"}, ".config"),
        ("linux", {"XDG_CONFIG_HOME": ""}, ".config"),
        ("darwin", {}, "Library/Application Support"),
        ("win32", {"APPDATA": ""}, "AppData/Roaming"),
    ],
)
def test_the_per_user_folder(place, monkeypatch, platform, env, tail):
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(Path, "home", lambda: place)
    os.environ.update(env)
    assert config.user_file() == place / tail / "atk-mcp" / "config.env"


def test_appdata_is_used_on_windows(place, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    os.environ["APPDATA"] = str(place / "roaming")
    assert config.user_file() == place / "roaming" / "atk-mcp" / "config.env"


# -- grants


def test_the_grants_are_exactly_these():
    assert grants.NAMES == {
        *("train_create", "train_start", "train_save", "train_stop"),
        "captions",
    }


def test_every_grant_can_be_enabled(monkeypatch):
    monkeypatch.setenv("ATK_ENABLE", ",".join(grants.NAMES))
    assert grants.enabled() == grants.NAMES


def test_unknown_grant_names_are_ignored(monkeypatch):
    monkeypatch.setenv("ATK_ENABLE", "train_start,delete_everything")
    assert grants.enabled() == {"train_start"}


def test_execution_is_off_by_default(monkeypatch):
    monkeypatch.delenv("ATK_ENABLE", raising=False)
    assert grants.enabled() == set()


# -- the command


def test_the_installed_command_prints_its_version(tmp_path):
    done = subprocess.run(
        [PROGRAM, "--version"],
        cwd=tmp_path,
        env=child_environment() | {"HOME": str(tmp_path)},
        capture_output=True,
        encoding="utf-8",
        timeout=60,
    )
    assert (done.returncode, done.stdout) == (0, "atk-mcp 0.4.1\n"), done.stderr


def test_an_uninstalled_package_has_an_unknown_version(monkeypatch):
    monkeypatch.setattr(config, "NAME", "atk-mcp-not-installed")
    assert config.package_version() == "unknown"


def test_without_a_command_a_bad_setting_stops_the_server(place, capsys):
    """stdout is for MCP only."""
    user_file("ATK_URL=http://example.org\n")
    assert cli.main([]) == 1
    out, err = capsys.readouterr()
    assert out == "" and "loopback" in err and err.count("\n") == 1


@pytest.mark.skipif(os.name != "posix", reason="shell commands for Linux")
@pytest.mark.parametrize("existing", [None, "ATK_TOKEN=keep\n"])
@pytest.mark.parametrize("folder", ["absolute", "relative", None])
def test_the_documented_commands_never_empty_a_settings_file(place, existing, folder):
    guide = (CHECKOUT / "docs/install.md").read_text(encoding="utf-8")
    blocks = re.findall(r"^```sh\n(.*?)^```", guide, re.M | re.S)
    [setup] = [b for b in blocks if "chmod 600" in b]
    os.environ["HOME"] = str(place)
    if folder is None:
        del os.environ["XDG_CONFIG_HOME"]
    elif folder == "relative":
        os.environ["XDG_CONFIG_HOME"] = folder
    path = config.user_file()
    if existing:
        write(path, existing).chmod(0o644)
    subprocess.run(["sh", "-eu", "-c", setup], check=True, env=os.environ)
    assert path.read_text(encoding="utf-8") == (existing or "")
    assert path.stat().st_mode & 0o777 == 0o600
