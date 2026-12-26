"""The MCP server over stdio. stdout carries MCP messages and nothing else."""

import asyncio
import base64
import inspect
import json
import logging
from dataclasses import dataclass

from mcp import types
from mcp.server import Server
from mcp.server.stdio import stdio_server
from pydantic import BaseModel, ConfigDict, ValidationError, create_model

from .client import Client, Problem
from .client_config import SERVER
from .config import package_version
from .recipe import word
from .runner import Workbench
from .store import Store


@dataclass(frozen=True)
class Kind:
    """What a tool may change, and so the hints a client gets. Hints never replace ATK_ENABLE."""

    name: str
    read_only: bool
    destructive: bool = False
    idempotent: bool | None = None  # MCP gives it a meaning only for tools that write

    def annotations(self) -> types.ToolAnnotations:
        return types.ToolAnnotations(
            read_only_hint=self.read_only,
            destructive_hint=self.destructive,
            idempotent_hint=self.idempotent,
            open_world_hint=False,
        )


# Changes nothing of the user's. It may keep local bookkeeping in ATK_STATE: handles and plans.
READ = Kind("read", read_only=True)

# Changes AI Toolkit's jobs or a dataset's captions. A stop can lose steps. The same plan never
# acts twice.
ACT = Kind("act", read_only=False, destructive=True, idempotent=True)

# Every tool, in the order clients see, with what it may change. There is no default: a new tool
# needs a kind here.
TOOLS: dict[str, Kind] = {
    "get_status": READ,
    "list_jobs": READ,
    "get_job": READ,
    "list_checkpoints": READ,
    "view_samples": READ,
    "score_samples": READ,
    "compare_jobs": READ,
    "list_models": READ,
    "list_datasets": READ,
    "check_captions": READ,
    "plan_new_training": READ,
    "plan_job_action": READ,
    "plan_caption_edit": READ,
    "plan_caption_restore": READ,
    "run_experiment": ACT,
    "get_experiment": READ,
    "list_experiments": READ,
}


def input_model(name: str, method) -> type[BaseModel]:
    """The method's parameters as a model that refuses unknown names and never converts a type."""
    fields = {
        p.name: (p.annotation, ... if p.default is p.empty else p.default)
        for p in inspect.signature(method).parameters.values()
    }
    strict = ConfigDict(extra="forbid", strict=True)
    return create_model(name, __config__=strict, **fields)


def wrong_argument(error: ValidationError) -> str:
    """The first wrong argument and what is wrong with it, never its value.

    Only the outer name: deeper ones, and any name we do not have, are the caller's own text.
    """
    first = error.errors(include_input=False, include_url=False)[0]
    return f"{word(first['loc'][0]) or '(unnamed)'}: {first['msg']}"


def answer(result: dict | tuple[dict, list[bytes]]) -> types.CallToolResult:
    data, pictures = result if isinstance(result, tuple) else (result, [])
    text = json.dumps(data, ensure_ascii=False, allow_nan=False)
    content = [types.TextContent(type="text", text=text)]
    content += [
        types.ImageContent(
            type="image", mime_type="image/png", data=base64.b64encode(p).decode()
        )
        for p in pictures
    ]
    return types.CallToolResult(content=content, structured_content=data)


def refusal(message: str) -> types.CallToolResult:
    content = [types.TextContent(type="text", text=message)]
    return types.CallToolResult(content=content, is_error=True)


def build(workbench: Workbench) -> Server:
    models = {name: input_model(name, getattr(workbench, name)) for name in TOOLS}
    tools = [
        types.Tool(
            name=name,
            description=getattr(workbench, name).__doc__,
            input_schema=models[name].model_json_schema(),
            annotations=kind.annotations(),
        )
        for name, kind in TOOLS.items()
    ]

    async def listing(ctx, params) -> types.ListToolsResult:
        return types.ListToolsResult(tools=tools)

    async def call(ctx, params: types.CallToolRequestParams) -> types.CallToolResult:
        name = params.name
        if name not in models:
            return refusal("Unknown tool. Read the tool list again.")
        try:
            args = models[name].model_validate(params.arguments or {})
        except ValidationError as exc:
            return refusal(f"Invalid tool arguments. {wrong_argument(exc)}")
        try:
            # Not model_dump(): a value must arrive as it was checked.
            values = {
                field: getattr(args, field) for field in models[name].model_fields
            }
            return answer(await asyncio.to_thread(getattr(workbench, name), **values))
        except Problem as exc:
            return refusal(str(exc))
        except Exception as exc:
            # Only the type: the text of an unexpected error can hold a path or a prompt.
            logging.getLogger(__name__).error(
                "Tool %s failed (%s)", name, type(exc).__name__
            )
            return refusal(
                "Unexpected AI Toolkit response or local file error. Run atk-mcp doctor."
            )

    return Server(
        SERVER, version=package_version(), on_list_tools=listing, on_call_tool=call
    )


async def serve() -> None:
    logging.getLogger("httpx").setLevel(logging.WARNING)
    client = Client()
    app = build(Workbench(client, Store(client.url)))
    async with stdio_server() as (reader, writer):
        await app.run(reader, writer, app.create_initialization_options())


def main() -> None:
    """Serve stdio with the settings already in the environment (see cli.py)."""
    asyncio.run(serve())
