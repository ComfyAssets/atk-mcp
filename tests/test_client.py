"""Which requests are sent, how often, and what an unclear reply becomes."""

import json
from pathlib import Path

import httpx
import pytest
from aitk_fake import Fake

from atk_mcp.client import RESPONSE_LIMIT, Client, Problem, Uncertain

ADDRESS = "http://127.0.0.1:8675"


def answering(handler, token=""):
    """A client of a server that is not the fake: for replies the real UI never gives."""
    return Client(ADDRESS, token, httpx.MockTransport(handler))


# Reads


@pytest.mark.parametrize(
    "path",
    [
        "/api/jobs/j1/start",
        "/api/jobs/j1/stop",
        "/api/jobs/j1/save_now",
        "/api/jobs/j1/delete",
        "/api/jobs/j1/kill",
        "/api/jobs/j1/mark_stopped",
        "/api/queue/0/start",
        "/api/queue/0/stop",
        "/api/jobs/j1/samples/../delete",
        "/api/jobs/../files",
        "/api/jobs/j1%2Fdelete/log",
        "/api/jobs?id=j1",
        "/api/jobs\n",
        "/api/datasets/listImages",
        "http://192.0.2.1/api/jobs",
    ],
)
def test_read_refuses_routes_that_act(client, fake, path):
    with pytest.raises(Problem):
        client.read(path)
    assert fake.calls == []


@pytest.mark.parametrize(
    "path",
    [
        "/api/jobs",
        "/api/queue",
        "/api/gpu",
        "/api/settings",
        "/api/model_archs",
        "/api/datasets/list",
        "/api/auth",
        "/api/jobs/j1/log",
        "/api/jobs/j1/loss",
        "/api/jobs/j1/files",
        "/api/jobs/j1/samples",
    ],
)
def test_read_routes_answer_and_change_nothing(client, fake, path):
    fake.add_job("one", id="j1")
    assert client.read(path) is not None
    assert fake.calls == [("GET", path)] and fake.acts == []


def test_read_passes_parameters(client, fake):
    fake.add_job("one", id="j1")
    fake.losses["j1"] = {"loss/loss": [(1, 0.5), (2, None), (3, 0.4)]}
    got = client.read("/api/jobs/j1/loss", since_step=2)
    assert got["series"]["loss/loss"] == {"steps": [2, 3], "values": [None, 0.4]}


def test_ask_sends_only_the_posts_that_read(client, fake):
    folder = fake.root / "datasets" / "cats"
    folder.mkdir(parents=True)
    (folder / "a.png").touch()
    got = client.ask("/api/datasets/listImages", {"datasetName": "cats"})
    assert got["images"] == ["a.png"] and fake.acts == []
    fake.calls.clear()
    for path in ("/api/jobs", "/api/settings", "/api/files/delete", "/api/img/delete"):
        with pytest.raises(Problem):
            client.ask(path, {})
    assert fake.calls == []


@pytest.mark.parametrize(
    "reply",
    [
        httpx.Response(500, json={"error": "/private/place"}),
        httpx.Response(200, html="<html>/private/place</html>"),
        httpx.Response(302, headers={"Location": "/api/jobs/j1/delete"}),
        httpx.ReadTimeout("/private/place"),
        httpx.ConnectError("/private/place"),
    ],
)
def test_a_failed_read_is_a_plain_problem(reply):
    """Nothing was changed, so nothing is uncertain, and the server's words are not repeated."""
    seen = []

    def handler(request):
        seen.append(request.url.path)
        if isinstance(reply, Exception):
            raise reply
        return reply

    with pytest.raises(Problem) as caught:
        answering(handler).read("/api/queue")
    assert not isinstance(caught.value, Uncertain)
    assert "private" not in str(caught.value) and seen == ["/api/queue"]


def test_an_oversized_reply_is_cut_off():
    sent = []

    def endless():
        while True:
            sent.append(1)
            yield b" " * 1024**2

    with pytest.raises(Problem, match="32 MiB"):
        answering(lambda _: httpx.Response(200, content=endless())).read("/api/queue")
    assert len(sent) <= RESPONSE_LIMIT // 1024**2 + 2


# Settings, address and token


def test_the_hugging_face_token_stays_inside(client, fake):
    fake.settings["HF_TOKEN"] = "hf_secret"
    got = client.settings()
    assert got["hf_token_set"] is True and "hf_secret" not in repr(got)


def test_a_plain_read_of_the_settings_has_no_token_either(client, fake):
    fake.settings |= {"HF_TOKEN": "hf_secret", "OTHER_KEY": "also secret"}
    got = client.read("/api/settings")
    assert "secret" not in repr(got)
    assert got["TRAINING_FOLDER"] == str(fake.root / "output")


def test_the_read_key_stays_inside(fake):
    """With a password the UI adds a key that opens every picture and file."""
    fake.token = "x"
    got = Client(ADDRESS, "x", fake.transport).read("/api/auth")
    assert got == {"isAuthenticated": True}


@pytest.mark.parametrize("body", [[], {}, {"isAuthenticated": "made-up-read-key"}])
def test_an_unreadable_auth_answer_is_a_problem(body):
    with pytest.raises(Problem) as caught:
        answering(lambda _: httpx.Response(200, json=body)).read("/api/auth")
    assert "made-up" not in str(caught.value)


def test_settings_are_paths(client, fake):
    assert client.settings() == {
        "training": fake.root / "output",
        "datasets": fake.root / "datasets",
        "models": fake.root / "models",
        "hf_token_set": False,
    }


def test_settings_without_folders_are_a_problem(client, fake):
    del fake.settings["TRAINING_FOLDER"]
    with pytest.raises(Problem):
        client.settings()


@pytest.mark.parametrize(
    "url",
    [
        "http://192.0.2.1:8675",
        "https://example.test",
        "http://localhost.example.test",
        "http://127.0.0.1:8675@example.test",
        "http://127.0.0.1:8675/path",
        "http://127.0.0.1:99999",
    ],
)
def test_only_loopback(url):
    with pytest.raises(Problem, match="ATK_URL"):
        Client(url)


def test_address_and_token_come_from_the_environment(monkeypatch):
    seen = []

    def handler(request):
        seen.append((str(request.url), request.headers.get("Authorization")))
        return httpx.Response(200, json={"queues": []})

    monkeypatch.setenv("ATK_URL", "http://localhost:9000/")
    monkeypatch.setenv("ATK_TOKEN", "sesame")
    Client(transport=httpx.MockTransport(handler)).read("/api/queue")
    monkeypatch.setenv("ATK_URL", "")
    monkeypatch.delenv("ATK_TOKEN")
    Client(transport=httpx.MockTransport(handler)).read("/api/queue")
    assert seen == [
        ("http://127.0.0.1:9000/api/queue", "Bearer sesame"),
        ("http://127.0.0.1:8675/api/queue", None),
    ]


def test_a_401_names_the_setting(client, fake):
    fake.token = "x"
    with pytest.raises(Problem, match="ATK_TOKEN"):
        client.jobs()


def test_the_right_token_is_accepted(fake):
    fake.token = "x"
    assert Client(ADDRESS, "x", fake.transport).jobs() == []


@pytest.mark.parametrize("token", ["two words", "line\nbreak", "caf\u00e9"])
def test_a_token_that_cannot_be_sent_is_named_not_shown(token):
    with pytest.raises(Problem, match="ATK_TOKEN") as caught:
        Client(ADDRESS, token)
    assert token not in str(caught.value)


# Jobs


def test_jobs_and_one_job(client, fake):
    fake.add_job("old", id="j1", status="completed")
    fake.add_job("new", id="j2", status="queued")
    assert [j["name"] for j in client.jobs()] == ["new", "old"]
    assert [j["name"] for j in client.jobs(active=True)] == ["new"]
    assert client.job("j1")["name"] == "old" and client.job("j3") is None


def test_active_jobs_are_not_seconds_old(client, fake):
    """The UI answers only_active from a cache of five seconds, too old to act on."""
    assert client.jobs(active=True) == []
    fake.add_job("theirs", id="j1", status="running")
    assert [j["id"] for j in client.jobs(active=True)] == ["j1"]


@pytest.mark.parametrize("job_id", ["", "../j1", "j1/delete", "j1\n"])
def test_a_job_id_that_is_none_is_refused(client, fake, job_id):
    for call in (client.job, lambda i: client.signal(i, "start")):
        with pytest.raises(Problem):
            call(job_id)
    assert fake.calls == []


# Requests that act


@pytest.mark.parametrize("kind", ["timeout", "500", "html"])
def test_a_signal_is_sent_once_and_ends_uncertain(client, fake, kind):
    fake.fail_next(kind)
    with pytest.raises(Uncertain):
        client.signal("j1", "start")
    assert fake.calls == [("GET", "/api/jobs/j1/start")]


@pytest.mark.parametrize("kind", ["timeout", "500", "html"])
def test_a_creation_and_a_queue_start_are_sent_once_too(client, fake, kind):
    fake.fail_next(kind)
    with pytest.raises(Uncertain):
        client.create_job("one", "0", {})
    fake.fail_next(kind)
    with pytest.raises(Uncertain):
        client.run_queue("0")
    assert fake.calls == [("POST", "/api/jobs"), ("GET", "/api/queue/0/start")]


@pytest.mark.parametrize(
    "reply",
    [
        httpx.Response(200, content=b"null"),
        httpx.Response(200, json=[]),
        httpx.Response(200, json={"error": "no"}),
        httpx.Response(200, json={"id": "another", "name": "another", "gpu_ids": "9"}),
        httpx.Response(302, headers={"Location": "/api/jobs/j1/start"}),
        httpx.Response(204),
    ],
)
@pytest.mark.parametrize(
    "act",
    [
        lambda c: c.signal("j1", "stop"),
        lambda c: c.run_queue("0"),
        lambda c: c.create_job("one", "0", {}),
    ],
)
def test_a_reply_about_something_else_is_uncertain(act, reply):
    seen = []

    def handler(request):
        seen.append(request.url.path)
        return reply

    with pytest.raises(Uncertain):
        act(answering(handler))
    assert len(seen) == 1


def test_an_action_that_never_left_is_not_uncertain():
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(Problem) as caught:
        answering(handler).signal("j1", "start")
    assert not isinstance(caught.value, Uncertain)


def test_a_missing_job_or_token_is_a_problem_not_uncertain(client, fake):
    for token in ("", "x"):  # 404, then 401
        fake.token = token
        with pytest.raises(Problem) as caught:
            client.signal("j1", "start")
        assert not isinstance(caught.value, Uncertain)


def test_a_refused_action_is_a_problem_not_uncertain():
    refusal = httpx.Response(403, json={"error": "Cross-origin request rejected"})
    with pytest.raises(Problem) as caught:
        answering(lambda _: refusal).signal("j1", "start")
    assert not isinstance(caught.value, Uncertain)


def test_each_signal_does_its_own_work(client, fake):
    job = fake.add_job("one", id="j1", status="running")
    client.signal("j1", "save_now")
    client.signal("j1", "sample_now")
    assert job["save_now"] and job["sample_now"] and not job["stop"]
    client.signal("j1", "stop")
    assert job["stop"]
    client.signal("j1", "start")
    assert job["status"] == "queued" and not job["stop"]
    assert fake.acts == [
        f"/api/jobs/j1/{name}" for name in ("save_now", "sample_now", "stop", "start")
    ]


@pytest.mark.parametrize("action", ["kill", "delete", "mark_stopped", "log", ""])
def test_other_signals_are_refused(client, fake, action):
    with pytest.raises(Problem):
        client.signal("j1", action)
    assert fake.calls == []


@pytest.mark.parametrize("gpu_ids", ["", "0,", "a", "0/stop#", "0\n"])
def test_a_gpu_list_that_is_none_is_refused(client, fake, gpu_ids):
    with pytest.raises(Problem):
        client.run_queue(gpu_ids)
    with pytest.raises(Problem):
        client.create_job("one", gpu_ids, {})
    assert fake.calls == []


@pytest.mark.parametrize("gpu_ids", ["0", "0,1", "mps"])
def test_a_queue_runs_for_each_kind_of_gpu_list(client, fake, gpu_ids):
    client.run_queue(gpu_ids)
    assert fake.queues[gpu_ids]["is_running"] is True


def test_a_new_job_is_stored_and_not_started(client, fake):
    config = {"job": "extension", "config": {"name": "one"}}
    made = client.create_job("one", "0", config)
    stored = fake.jobs[made["id"]]
    assert json.loads(stored["job_config"]) == config
    assert stored["status"] == "stopped" and fake.acts == ["/api/jobs"]


def test_a_mac_may_change_the_gpu_list():
    """On a Mac the UI stores mps whatever was asked."""
    row = {"id": "j1", "name": "one", "gpu_ids": "mps"}
    made = answering(lambda _: httpx.Response(200, json=row)).create_job("one", "0", {})
    assert made["gpu_ids"] == "mps"


def test_a_taken_name_is_a_problem_not_uncertain(client, fake):  # the UI answers 409
    client.create_job("same", "0", {})
    with pytest.raises(Problem, match="name") as caught:
        client.create_job("same", "0", {})
    assert not isinstance(caught.value, Uncertain)


@pytest.mark.parametrize("value", [float("nan"), Path("x")])
def test_a_config_that_is_not_json_is_never_sent(client, fake, value):
    with pytest.raises(Problem) as caught:
        client.create_job("one", "0", {"lr": value})
    assert not isinstance(caught.value, Uncertain) and fake.calls == []


# The fake itself, where later tests lean on it


def test_the_fakes_queue_works_like_the_real_one(tmp_path):
    fake = Fake(tmp_path)
    client = Client(ADDRESS, "", fake.transport)
    first, second = fake.add_job("first", id="j1"), fake.add_job("second", id="j2")
    client.signal("j1", "start")
    client.signal("j2", "start")
    fake.tick()
    assert first["status"] == "queued"  # the queue is not running yet
    client.run_queue("0")
    fake.tick()
    fake.tick()
    assert (first["status"], second["status"]) == ("running", "queued")
    first["status"] = "completed"
    fake.tick()
    assert second["status"] == "running"
    second["status"] = "completed"
    fake.tick()
    assert fake.queues["0"]["is_running"] is False


def test_the_fakes_log_starts_with_the_last_5_mib(client, fake):
    fake.add_job("one", id="j1")
    path = fake.root / "output" / "one" / "log.txt"
    path.parent.mkdir(parents=True)
    tail = b"kept\n" + b"x" * (5 * 1024**2 - 9)
    data = b"first\ncut line\n" + tail  # the tail begins inside "cut line"
    path.write_bytes(data)
    whole = {"log": tail.decode(), "offset": len(data), "reset": True}
    assert client.read("/api/jobs/j1/log") == whole
    assert client.read("/api/jobs/j1/log", offset=len(data) + 1) == whole
    # an incremental read is neither capped nor cut
    assert client.read("/api/jobs/j1/log", offset=1) == {
        "log": data[1:].decode(),
        "offset": len(data),
        "reset": False,
    }
