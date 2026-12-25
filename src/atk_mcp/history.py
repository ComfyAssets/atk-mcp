"""list_experiments: the record of what was run. It reads local records only."""

import base64
import json
import re
from typing import Annotated, Literal

from pydantic import Field

from .client import Problem

PageSize = Annotated[int, Field(ge=1, le=100)]
PageCursor = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,200}$")]
State = Literal[
    "submitted", "running", "complete", "partial", "failed", "busy", "unknown"
]
STATES = frozenset(State.__args__)
OPERATION = re.compile(r"[a-z_]{1,40}")


def encode(position: int, state: str | None) -> str:
    raw = json.dumps([position, state]).encode()
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def decode(cursor: str, state: str | None) -> int:
    try:
        raw = base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4))
        position, seen = json.loads(raw)
    except (ValueError, TypeError, RecursionError):
        position = seen = None
    if type(position) is not int or not 0 <= position < 2**63:
        raise Problem("Invalid cursor. List again without a cursor.")
    if seen != state:
        raise Problem("This cursor belongs to another filter. Give the same state.")
    return position


def item(key: str, body: dict, created: str) -> dict:
    plan = body.get("plan") if isinstance(body.get("plan"), dict) else {}
    operation, state = plan.get("operation"), body.get("state")
    known = isinstance(operation, str) and OPERATION.fullmatch(operation)
    return {
        "experiment_id": key,
        "operation": operation if known else None,
        "state": state if isinstance(state, str) and state in STATES else None,
        "created": created,
    }


class History:
    def list_experiments(
        self,
        state: State | None = None,
        limit: PageSize = 20,
        cursor: PageCursor | None = None,
    ) -> dict:
        """List the plans that were run through this server, newest first, with the operation, state and creation time of each. Filter by state. For the next page pass next_cursor with the same state; new experiments never shift it. Reads local records only, so it does not show what was done in AI Toolkit's own web UI."""
        after = decode(cursor, state) if cursor else None
        where, params = "1", []
        if state:
            where, params = "json_extract(e.body, '$.state') = ?", [state]
        rows, more = self.store.experiments(where, params, after, limit)
        return {
            "experiments": [
                item(key, json.loads(body), created) for _, key, body, created in rows
            ],
            "next_cursor": encode(rows[-1][0], state) if more else None,
        }
