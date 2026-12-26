"""atk-mcp doctor against a synthetic AI Toolkit."""

import json
import os
import sys
from pathlib import Path

import httpx
import pytest
from aitk_fake import touch

from atk_mcp import cli, doctor

TOKEN, HF_TOKEN = "made-up-token", "made-up-hf-token"


@pytest.fixture
def home(tmp_path, monkeypatch, fake):
    monkeypatch.setattr(os, "environ", os.environ.copy())
    for name in list(os.environ):
        if name.startswith("ATK_"):
            del os.environ[name]
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    os.environ.update(HOME=str(tmp_path), XDG_CONFIG_HOME=str(tmp_path / "xdg"))
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    fake.token, fake.settings["HF_TOKEN"] = TOKEN, HF_TOKEN
    for folder in ("output", "datasets"):
        (tmp_path / folder).mkdir()
    return tmp_path


def settings(home, mode=0o600, **values):
    path = home / "xdg/atk-mcp/config.env"
    path.parent.mkdir(parents=True, exist_ok=True)
    values = {"ATK_TOKEN": TOKEN} | values
    path.write_text("".join(f"{k}='{v}'\n" for k, v in values.items()), "utf-8")
    path.chmod(mode)
    return path


def check(capsys, transport, **options):
    code = doctor.main(as_json=True, transport=transport, **options)
    out = capsys.readouterr().out
    assert TOKEN not in out and HF_TOKEN not in out
    data = json.loads(out)
    assert data["exit_code"] == code and data["ok"] is (code == 0)
    for row in data["checks"]:
        assert row["fix"] or row["status"] in ("ok", "skip")
    return code, {row["name"]: row for row in data["checks"]}


def tree(folder):
    return sorted((str(p), p.stat().st_mtime_ns) for p in folder.rglob("*"))


def test_a_healthy_setup_passes_and_nothing_is_written(home, capsys, fake):
    settings(home)
    before = tree(home)
    code, rows = check(capsys, fake.transport)
    assert code == 0
    assert {name: row["status"] for name, row in rows.items()} == {
        "settings": "ok",
        "system": "ok",
        "grants": "ok",
        "state": "ok",
        "toolkit": "ok",
        "token": "ok",
        "folders": "ok",
        "scoring": "skip",
    }
    assert rows["grants"]["detail"] == "Nothing is allowed. You can look and plan."
    assert fake.calls == [("GET", "/api/auth"), ("GET", "/api/settings")]
    assert fake.acts == [] and tree(home) == before


def test_the_only_path_shown_is_the_settings_files(home, capsys, fake):
    settings(home, ATK_STATE=home / "private-state")
    fake.settings["TRAINING_FOLDER"] = str(home / "private-gone")
    _, rows = check(capsys, fake.transport)
    text = json.dumps(rows)
    assert "~/xdg/atk-mcp/config.env" in text
    assert "private-" not in text and str(home) not in text


def test_an_existing_state_folder_is_not_opened(home, capsys, fake):
    settings(home, ATK_STATE=home / "state")
    (home / "state").mkdir()
    (home / "state/records.sqlite").write_text("not a database", "utf-8")
    before = tree(home)
    code, rows = check(capsys, fake.transport)
    assert code == 0 and "exists" in rows["state"]["detail"]
    assert tree(home) == before


@pytest.mark.parametrize("value", ["{home}/file", "{home}/file/below", "relative"])
def test_an_unusable_state_folder(home, capsys, fake, value):
    (home / "file").touch()
    settings(home, ATK_STATE=value.format(home=home))
    code, rows = check(capsys, fake.transport)
    assert code == doctor.SETTINGS and rows["state"]["status"] == "fail"


def test_no_token_needed_and_none_set(home, capsys, fake):
    fake.token = ""
    settings(home, ATK_TOKEN="")
    code, rows = check(capsys, fake.transport)
    assert code == 0 and "No token" in rows["token"]["detail"]


@pytest.mark.parametrize("token, text", [("wrong", "Correct"), ("", "Set")])
def test_a_wrong_or_missing_token(home, capsys, fake, token, text):
    settings(home, ATK_TOKEN=token)
    code, rows = check(capsys, fake.transport)
    assert code == doctor.TOKEN and rows["toolkit"]["status"] == "ok"
    assert rows["token"]["status"] == "fail" and text in rows["token"]["fix"]
    assert rows["folders"]["status"] == "skip"


def test_unreachable_and_not_ai_toolkit(home, capsys):
    settings(home)

    def refuse(request):
        raise httpx.ConnectError("refused")

    for handler in (refuse, lambda request: httpx.Response(200, text="hello")):
        code, rows = check(capsys, httpx.MockTransport(handler))
        assert code == doctor.UNREACHABLE and rows["toolkit"]["status"] == "fail"
        assert rows["token"]["status"] == rows["folders"]["status"] == "skip"


@pytest.mark.parametrize(
    "values", [{"ATK_URL": "http://user:hidden@example.org"}, {"ATK_TOKEN": "hid den"}]
)
def test_an_invalid_address_or_token_sends_nothing(home, capsys, fake, values):
    settings(home, **values)
    code, rows = check(capsys, fake.transport)
    assert code == doctor.SETTINGS and rows["toolkit"]["status"] == "fail"
    assert "hid" not in json.dumps(rows) and fake.calls == []


@pytest.mark.parametrize("value", ["{home}/gone", "{home}/file", "output", ""])
def test_a_folder_that_cannot_be_read_here(home, capsys, fake, value):
    (home / "file").touch()
    (home / "work/output").mkdir()  # below our working folder, which is not the UI's
    settings(home)
    fake.settings["DATASETS_FOLDER"] = value.format(home=home)
    code, rows = check(capsys, fake.transport)
    assert code == doctor.SETTINGS and rows["folders"]["status"] == "fail"
    if value:
        assert "datasets" in rows["folders"]["detail"]
        assert "training" not in rows["folders"]["detail"]


def test_a_check_does_not_wait_as_long_as_a_tool(home, capsys, fake):
    settings(home)
    waits = []

    def handler(request):
        waits.append(request.extensions["timeout"]["read"])
        return fake.handle(request)

    assert check(capsys, httpx.MockTransport(handler))[0] == 0
    assert waits == [doctor.TIMEOUT] * 2


def test_a_lost_settings_answer_is_unreachable(home, capsys, fake):
    settings(home)

    def handler(request):
        if request.url.path == "/api/settings":
            raise httpx.ReadTimeout("slow")
        return fake.handle(request)

    code, rows = check(capsys, httpx.MockTransport(handler))
    assert code == doctor.UNREACHABLE and rows["folders"]["status"] == "fail"


@pytest.mark.parametrize(
    "value, status, text",
    [
        ("train_save,train_start", "ok", "train_save, train_start"),
        ("train_save, train_start", "warn", "1 name(s)"),
        ("everything", "warn", "Nothing is allowed"),
    ],
)
def test_grants(home, capsys, fake, value, status, text):
    settings(home, ATK_ENABLE=value)
    code, rows = check(capsys, fake.transport)
    assert code == 0 and rows["grants"]["status"] == status
    assert text in rows["grants"]["detail"] and "everything" not in json.dumps(rows)


@pytest.mark.parametrize("platform", ["win32", "freebsd14"])
def test_an_untested_system_is_a_warning(home, capsys, fake, monkeypatch, platform):
    path = settings(home)
    monkeypatch.setattr(sys, "platform", platform)
    code, rows = check(capsys, fake.transport, explicit=str(path))
    assert code == 0 and rows["system"]["status"] == "warn"
    assert "untested" in rows["system"]["detail"]


def test_a_missing_named_file_stops_the_check(home, capsys, fake):
    code, rows = check(capsys, fake.transport, explicit=str(home / "gone.env"))
    assert code == doctor.SETTINGS and list(rows) == ["settings"]
    assert "~/gone.env" in rows["settings"]["detail"] and fake.calls == []


def test_no_settings_file_says_where_to_put_one(home, capsys, fake):
    fake.token = ""
    code, rows = check(capsys, fake.transport)
    assert code == 0 and rows["settings"]["status"] == "warn"
    assert "~/xdg/atk-mcp/config.env" in rows["settings"]["fix"]


def test_a_settings_file_others_can_read_is_a_warning(home, capsys, fake):
    settings(home, mode=0o644)
    code, rows = check(capsys, fake.transport)
    assert code == 0 and rows["settings"]["status"] == "warn"


def test_the_lowest_code_wins():
    checks = [
        doctor.fail("a", doctor.TOKEN, "", ""),
        doctor.fail("b", doctor.UNREACHABLE, "", ""),
        doctor.warn("c", "", ""),
    ]
    assert doctor.exit_code(checks) == doctor.UNREACHABLE == 4
    assert (doctor.SETTINGS, doctor.TOKEN) == (3, 5)


def test_the_text_report_says_what_to_do(home, capsys, monkeypatch):
    path = str(settings(home, ATK_URL="http://example.org"))
    for args in (
        ["doctor"],
        ["--config", path, "doctor"],
        ["doctor", "--config", path],
    ):
        assert cli.main(args) == 3
        out = capsys.readouterr().out
        assert out.startswith("atk-mcp 0.3.0\n") and "FAIL  toolkit: " in out
        assert "Not ready (exit code 3)." in out


def test_the_scoring_line_is_optional_and_never_fails(home, capsys, fake):
    source, models = home / "private-source", home / "private-models"
    touch(source / "kikotools/tools/likeness_score", "logic.py")
    touch(models, "det_10g.onnx")
    values = {"PYTHON": sys.executable, "SOURCE": source, "MODELS": models}
    values = {f"ATK_SCORE_{name}": value for name, value in values.items()}
    settings(home, **values)
    code, rows = check(capsys, fake.transport)
    assert code == 0 and rows["scoring"]["status"] == "warn"
    assert "ATK_SCORE_MODELS" in rows["scoring"]["detail"]
    assert "private" not in json.dumps(rows)
    touch(models, "adaface_vit_base_webface4m.safetensors")
    for name in values:
        del os.environ[name]
    code, rows = check(capsys, fake.transport)
    assert code == 0 and rows["scoring"]["status"] == "ok"
