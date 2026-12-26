"""The tools as an MCP client sees them."""

import json
import os
import socket
import sys
from pathlib import Path

import httpx
import pytest
from children import child_environment
from mcp import Client as McpClient
from mcp import ClientSession, StdioServerParameters, stdio_client

from atk_mcp import server
from atk_mcp.client import Client, Problem
from atk_mcp.runner import Workbench

# scripts/check_package.py names a command that is installed outside this checkout.
PROGRAM = Path(
    os.getenv("ATK_MCP_COMMAND") or Path(sys.executable).with_name("atk-mcp")
)
in_a_loop = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def closed_url():
    """An address that refuses connections: the port is taken but nobody listens."""
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        yield f"http://127.0.0.1:{taken.getsockname()[1]}"


@pytest.fixture
async def session(tmp_path, closed_url):
    """The installed program over stdio, started without a command."""
    home = {"HOME": str(tmp_path), "XDG_CONFIG_HOME": str(tmp_path / "xdg")}
    settings = {"ATK_URL": closed_url, "ATK_STATE": "", "ATK_ENABLE": "train_save"}
    params = StdioServerParameters(
        command=str(PROGRAM), cwd=tmp_path, env=child_environment() | home | settings
    )
    async with stdio_client(params) as streams, ClientSession(*streams) as client:
        started = await client.initialize()
        assert (started.server_info.name, started.server_info.version) == (
            "atk",
            "0.4.1",
        )
        yield client


@pytest.fixture
async def broken_session(lab, monkeypatch):
    def broken():
        raise RuntimeError("/home/x")

    monkeypatch.setattr(lab.workbench, "get_status", broken)
    async with McpClient(server.build(lab.workbench)) as client:
        yield client


# -- the protocol


@in_a_loop
async def test_the_program_serves_its_tools_over_stdio(session, tmp_path):
    tools = (await session.list_tools()).tools
    assert [t.name for t in tools] == [
        "get_status",
        "list_jobs",
        "get_job",
        "list_checkpoints",
        "view_samples",
        "score_samples",
        "compare_jobs",
        "list_models",
        "list_datasets",
        "check_captions",
        "plan_new_training",
        "plan_job_action",
        "plan_caption_edit",
        "plan_caption_restore",
        "run_experiment",
        "get_experiment",
        "list_experiments",
    ]
    for tool in tools:
        assert tool.description
        hints = tool.annotations
        acts = tool.name == "run_experiment"
        assert hints.read_only_hint is not acts and hints.destructive_hint is acts
        assert hints.open_world_hint is False
        assert tool.input_schema["additionalProperties"] is False
    result = await session.call_tool("get_status", {})
    assert not result.is_error
    assert result.structured_content["reachable"] is False
    assert result.structured_content["grants"] == ["train_save"]
    assert json.loads(result.content[0].text) == result.structured_content
    assert (tmp_path / ".local/state/atk-mcp").is_dir()  # the default folder


@in_a_loop
async def test_unknown_and_wrongly_typed_arguments_are_refused(session):
    for args in ({"limit": 5, "surprise": 1}, {"limit": "5"}):
        assert (await session.call_tool("list_experiments", args)).is_error
    assert not (await session.call_tool("list_experiments", {"limit": 5})).is_error


@in_a_loop
@pytest.mark.parametrize(
    ("args", "said"),
    [
        ({"limit": "secret"}, "limit: Input should be a valid integer"),
        ({"limit": 0}, "limit: Input should be greater than or equal to 1"),
        ({"colour": "secret"}, "colour: Extra inputs are not permitted"),
        # An unknown name is the caller's own text, so only a plain word comes back.
        ({"/secret/x y": 1}, "(unnamed): Extra inputs are not permitted"),
    ],
)
async def test_a_refusal_names_the_argument_and_not_its_value(lab, args, said):
    async with McpClient(server.build(lab.workbench)) as client:
        result = await client.call_tool("list_experiments", args)
    assert result.is_error
    assert result.content[0].text == f"Invalid tool arguments. {said}"


@in_a_loop
async def test_a_refusal_names_only_the_argument_of_a_nested_value(lab):
    args = {
        "name": "fresh",
        "dataset": lab.pictures,
        "trigger": None,
        "prompts": ["a hill"],
        "changes": {"/secret/x": {"a": 1}},
    }
    async with McpClient(server.build(lab.workbench)) as client:
        result = await client.call_tool("plan_new_training", args)
    text = result.content[0].text
    assert text.startswith("Invalid tool arguments. changes: ")
    assert "secret" not in text


@in_a_loop
async def test_a_job_is_named_by_its_handle_only(lab):
    async with McpClient(server.build(lab.workbench)) as client:
        for tool in ("get_job", "list_checkpoints"):
            assert not (await client.call_tool(tool, {"job": lab.done_job})).is_error
            for bad in ("j1", "mabel", "../mabel", f"{lab.done_job}\n"):
                assert (await client.call_tool(tool, {"job": bad})).is_error


@in_a_loop
async def test_an_unexpected_error_hides_its_text(broken_session, caplog):
    result = await broken_session.call_tool("get_status", {})
    assert result.is_error and "/home/" not in result.content[0].text
    assert "RuntimeError" in caplog.text and "/home/" not in caplog.text


@in_a_loop
async def test_a_problem_reaches_the_client_as_it_is(lab, monkeypatch):
    def refused():
        raise Problem("Say this.")

    monkeypatch.setattr(lab.workbench, "get_status", refused)
    async with McpClient(server.build(lab.workbench)) as client:
        result = await client.call_tool("get_status", {})
        assert result.is_error and result.content[0].text == "Say this."
        assert (await client.call_tool("no_such_tool", {})).is_error


@in_a_loop
async def test_pictures_follow_the_data(lab, monkeypatch):
    monkeypatch.setattr(lab.workbench, "get_status", lambda: ({"a": 1}, [b"png"]))
    async with McpClient(server.build(lab.workbench)) as client:
        result = await client.call_tool("get_status", {})
    assert result.structured_content == {"a": 1}
    text, picture = result.content
    assert json.loads(text.text) == {"a": 1}
    assert (picture.mime_type, picture.data) == ("image/png", "cG5n")


# -- get_status


def test_status_names_grants_and_queues(lab):
    got = lab.workbench.get_status()
    assert got["grants"] == []
    assert got["queues"] == [{"gpu_ids": "0", "running": False, "waiting": 0}]


def test_status_shows_the_gpus_and_the_jobs_that_are_active(lab, monkeypatch):
    monkeypatch.setenv("ATK_ENABLE", "train_stop,train_save,nonsense")
    lab.job("j2", "ada", status="running", step=12, total_steps=500)
    lab.job("j3", "bea", status="queued", total_steps=700)
    lab.configure("j2", train={"steps": 900})  # extended: the row keeps the old number
    lab.configure("j3", train={"steps": None})
    got = lab.workbench.get_status()
    assert got["reachable"] is True and got["problems"] == []
    assert got["grants"] == ["train_save", "train_stop"]
    assert got["gpus"] == [
        {
            "index": 0,
            "name": "Synthetic GPU",
            "memory_used_mib": 576,
            "memory_total_mib": 24576,
            "utilization_percent": 0,
            "temperature_c": 40,
        }
    ]
    assert got["queues"] == [{"gpu_ids": "0", "running": False, "waiting": 1}]
    assert got["active_jobs"] == [
        {
            "job": lab.workbench.job_handle("j3"),
            "name": "bea",
            "state": "queued",
            "gpu_ids": "0",
            "step": 0,
            "total_steps": 700,
        },
        {
            "job": lab.workbench.job_handle("j2"),
            "name": "ada",
            "state": "running",
            "gpu_ids": "0",
            "step": 12,
            "total_steps": 900,
        },
    ]


def test_an_active_job_with_a_path_as_its_name_is_named_by_its_handle_only(lab):
    lab.job("j2", "collection/private-run", status="running")
    (item,) = lab.workbench.get_status()["active_jobs"]
    assert (item["job"], item["name"]) == (lab.workbench.job_handle("j2"), None)


def test_status_holds_no_path_token_or_prompt_and_acts_on_nothing(lab):
    lab.fake.token = lab.fake.settings["HF_TOKEN"] = "hidden-value"
    client = Client("http://127.0.0.1:8675", "hidden-value", lab.fake.transport)
    lab.job("j2", "ada", status="running", info=f"Error in {lab.root}")
    text = json.dumps(Workbench(client, lab.workbench.store).get_status())
    assert '"ada"' in text
    for private in ("hidden-value", str(lab.root), "/invented", "photo of"):
        assert private not in text
    assert lab.fake.acts == []


def workbench_with(lab, handler, token=""):
    client = Client("http://127.0.0.1:8675", token, httpx.MockTransport(handler))
    return Workbench(client, lab.workbench.store)


def test_an_unreachable_ui_is_an_answer_with_nothing_guessed(lab, monkeypatch):
    monkeypatch.setenv("ATK_ENABLE", "train_start")
    tried = []

    def refuse(request):
        tried.append(request.url.path)
        raise httpx.ConnectError("refused")

    got = workbench_with(lab, refuse).get_status()
    assert got["reachable"] is False and got["grants"] == ["train_start"]
    assert got["gpus"] is got["queues"] is got["active_jobs"] is None
    assert len(got["problems"]) == 1 and "does not answer" in got["problems"][0]
    assert len(tried) == 1


def test_a_missing_token_is_not_called_unreachable(lab):
    lab.fake.token = "right"
    got = workbench_with(lab, lab.fake.handle, "wrong").get_status()
    assert got["reachable"] is True and got["queues"] is None
    assert len(got["problems"]) == 1 and "ATK_TOKEN" in got["problems"][0]


@pytest.mark.parametrize(
    "reply",
    [
        httpx.Response(500, json={"gpus": [], "error": "/home/x"}),
        httpx.Response(200, json={"gpus": [], "error": "/home/x not found"}),
        httpx.Response(200, json={"gpus": ["odd"]}),
        httpx.Response(200, json=[]),
    ],
)
def test_one_unreadable_part_does_not_hide_the_others(lab, reply):
    def handler(request):
        return reply if request.url.path == "/api/gpu" else lab.fake.handle(request)

    got = workbench_with(lab, handler).get_status()
    assert got["reachable"] is True and got["gpus"] is None
    assert got["queues"] and got["active_jobs"] == []
    assert len(got["problems"]) == 1 and "/home/" not in got["problems"][0]


def test_status_does_not_wait_long_for_a_ui_that_never_answers(lab):
    waits = []

    def handler(request):
        waits.append(request.extensions["timeout"]["read"])
        return lab.fake.handle(request)

    workbench = workbench_with(lab, handler)
    workbench.get_status()
    assert waits == [10] * 4
    workbench.client.jobs()  # other tools keep the client's own limit
    assert waits[4:] == [60]


@in_a_loop
async def test_a_plan_can_be_made_through_the_protocol(lab):
    async with McpClient(server.build(lab.workbench)) as client:
        args = {
            "name": "fresh",
            "dataset": lab.pictures,
            "trigger": "zetxil",
            "prompts": ["a red kite"],
            "from_job": lab.done_job,
            "changes": {"train.lr": 1, "datasets.resolution": [512]},
        }
        got = await client.call_tool("plan_new_training", args)
        assert not got.is_error
        assert got.structured_content["plan_id"].startswith("plan-")
        for bad in ({"steps": "5"}, {"steps": True}, {"extra": 1}, {"dataset": "x"}):
            assert (await client.call_tool("plan_new_training", args | bad)).is_error
    assert lab.fake.acts == []


@in_a_loop
async def test_a_plan_can_be_run_through_the_protocol(lab, grant):
    grant("train_start")
    async with McpClient(server.build(lab.workbench)) as client:
        args = {"job": lab.done_job, "action": "start"}
        got = await client.call_tool("plan_job_action", args)
        assert not got.is_error
        plan = {"plan_id": got.structured_content["plan_id"]}
        assert not (await client.call_tool("run_experiment", plan)).is_error
        lab.run(plan["plan_id"])
        found = {"experiment_id": plan["plan_id"].replace("plan-", "exp-")}
        done = await client.call_tool("get_experiment", found)
        assert done.structured_content["state"] == "complete"
        for bad in ({"action": "kill"}, {"action": "delete"}, {"save_first": "no"}):
            assert (await client.call_tool("plan_job_action", args | bad)).is_error
        for bad in ("exp-1", found["experiment_id"], "../x"):
            assert (await client.call_tool("run_experiment", {"plan_id": bad})).is_error


# -- list_experiments


def record(lab, number, state="complete", **plan):
    key = f"exp-{number:024x}"
    lab.workbench.store.put(key, {"state": state, "plan": plan})
    return key


def test_experiments_are_listed_in_pages(lab):
    keys = [record(lab, n, operation="start") for n in range(3)]
    first = lab.workbench.list_experiments(limit=2)
    assert [e["experiment_id"] for e in first["experiments"]] == [keys[2], keys[1]]
    assert first["experiments"][0]["operation"] == "start"
    assert first["experiments"][0]["state"] == "complete"
    assert first["experiments"][0]["created"].endswith("Z")
    record(lab, 9)  # a new one never shifts the next page
    last = lab.workbench.list_experiments(limit=2, cursor=first["next_cursor"])
    assert [e["experiment_id"] for e in last["experiments"]] == [keys[0]]
    assert last["next_cursor"] is None


def test_experiments_can_be_filtered_by_state(lab):
    record(lab, 1)
    failed = record(lab, 2, state="failed")
    got = lab.workbench.list_experiments(state="failed")["experiments"]
    assert [e["experiment_id"] for e in got] == [failed]


def test_a_cursor_belongs_to_its_filter(lab):
    for number in range(2):
        record(lab, number)
    cursor = lab.workbench.list_experiments(limit=1)["next_cursor"]
    with pytest.raises(Problem, match="same state"):
        lab.workbench.list_experiments(state="complete", cursor=cursor)
    for bad in ("x", "bnVsbA", "W10"):
        with pytest.raises(Problem, match="cursor"):
            lab.workbench.list_experiments(cursor=bad)


def test_a_listing_shows_nothing_else_of_a_record(lab):
    record(lab, 1, operation="create", config={"prompt": "secret words"})
    record(lab, 2, state="/home/x", operation="/home/x")
    got = lab.workbench.list_experiments()["experiments"]
    assert (got[0]["state"], got[0]["operation"]) == (None, None)
    assert "secret" not in json.dumps(got)
