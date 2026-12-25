"""The only way to AI Toolkit's web UI.

In its API many GET requests change something, so the method says nothing about safety. Every
route is matched as a full string against a short list; anything else is refused before a
request. A request that acts is sent once, and a reply that does not confirm it is Uncertain.
"""

import json
import os
import re
from pathlib import Path
from typing import Any, Literal

import httpx

from .config import Problem

__all__ = ["Client", "NeedsToken", "Problem", "Uncertain"]

DEFAULT_URL = "http://127.0.0.1:8675"
RESPONSE_LIMIT = 32 * 1024**2
TIMEOUT_SECONDS = 60
JOB_ID = r"[0-9a-zA-Z-]+"
GPU_IDS = r"[0-9]+(,[0-9]+)*|mps"
READS = re.compile(
    r"/api/(jobs|queue|gpu|settings|model_archs|datasets/list|auth"
    rf"|jobs/{JOB_ID}/(log|loss|files|samples))"
)
# These compute an answer and change nothing.
READ_POSTS = frozenset({"/api/datasets/listImages", "/api/caption/getBatch"})
SIGNALS = frozenset({"start", "stop", "save_now", "sample_now"})
ACTIVE = frozenset({"running", "queued", "stopping"})
FOLDERS = {
    "training": "TRAINING_FOLDER",
    "datasets": "DATASETS_FOLDER",
    "models": "MODELS_PATH",
}
# The connection was never made, so nothing was sent.
UNSENT = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)


class Uncertain(Problem):
    """A request that acts was sent, and nobody knows whether it worked. Never send it again."""


class NeedsToken(Problem):
    """The UI answered, and it does not accept our token or the lack of one."""


def loopback_origin(url: str) -> str:
    """The address, when it is a loopback HTTP origin; any other host is refused."""
    url = url.rstrip("/")
    found = re.fullmatch(
        r"http://(?:127\.0\.0\.1|localhost|\[::1\])(?::([0-9]{1,5}))?", url
    )
    if not found:
        raise Problem(f"Use a loopback HTTP address for ATK_URL, like {DEFAULT_URL}.")
    if found[1] and not 1 <= int(found[1]) <= 65535:
        raise Problem("The port in ATK_URL must be between 1 and 65535.")
    return url.replace("localhost", "127.0.0.1")


def authorization(token: str) -> dict[str, str]:
    if not token:
        return {}
    # The UI splits the header at spaces, so a token with one can never match.
    if not re.fullmatch(r"[!-~]+", token):
        raise Problem("ATK_TOKEN may hold only plain characters and no spaces.")
    return {"Authorization": f"Bearer {token}"}


def check_job_id(job_id: str):
    if not re.fullmatch(JOB_ID, job_id):
        raise Problem("This is not a job ID.")


def check_gpu_ids(gpu_ids: str):
    if not re.fullmatch(GPU_IDS, gpu_ids):
        raise Problem('A GPU list looks like "0", "0,1" or "mps".')


def public_settings(data: Any) -> dict:
    """The three folders and whether a token is set; no other value leaves the client."""
    if not isinstance(data, dict):
        raise Problem("AI Toolkit sent settings that cannot be read.")
    return {key: data.get(key) for key in FOLDERS.values()} | {
        "hf_token_set": bool(data.get("HF_TOKEN"))
    }


def public_auth(data: Any) -> dict:
    """Whether the UI accepts us. With a password it also sends a key that opens its files."""
    accepted = data.get("isAuthenticated") if isinstance(data, dict) else None
    if not isinstance(accepted, bool):
        raise Problem("AI Toolkit sent a sign-in answer that cannot be read.")
    return {"isAuthenticated": accepted}


# Answers that hold a credential, and what of them may leave the client.
PUBLIC = {"/api/settings": public_settings, "/api/auth": public_auth}


class Client:
    def __init__(
        self,
        url: str | None = None,
        token: str | None = None,
        transport: httpx.BaseTransport | None = None,
        timeout: float = TIMEOUT_SECONDS,
    ):
        if url is None:
            url = os.getenv("ATK_URL", "") or DEFAULT_URL
        if token is None:
            token = os.getenv("ATK_TOKEN", "")
        self.url = loopback_origin(url)
        self._http = httpx.Client(
            base_url=self.url,
            headers=authorization(token),
            transport=transport,
            trust_env=False,  # no proxy between here and loopback
            follow_redirects=False,
            timeout=timeout,
        )

    # Requests that only look

    def read(self, path: str, *, timeout: float | None = None, **params) -> Any:
        """GET one of the routes that change nothing. timeout replaces the client's own."""
        if not READS.fullmatch(path):
            raise Problem("This AI Toolkit request is not a permitted read.")
        data = self._send("GET", path, params=params, timeout=timeout)
        public = PUBLIC.get(path)
        return public(data) if public else data

    def ask(self, path: str, body: dict) -> Any:
        """POST to one of the routes that only compute an answer."""
        if path not in READ_POSTS:
            raise Problem("This AI Toolkit request is not a permitted read.")
        return self._send("POST", path, body=body)

    def settings(self) -> dict:
        data = self.read("/api/settings")
        folders = {name: data[key] for name, key in FOLDERS.items()}
        if not all(isinstance(value, str) and value for value in folders.values()):
            raise Problem("AI Toolkit did not say where its folders are.")
        return {name: Path(value) for name, value in folders.items()} | {
            "hf_token_set": data["hf_token_set"]
        }

    def jobs(self, active: bool = False, timeout: float | None = None) -> list[dict]:
        """All jobs, newest first; with active, those that run, wait or are stopping."""
        data = self.read("/api/jobs", timeout=timeout)
        rows = data.get("jobs") if isinstance(data, dict) else None
        if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
            raise Problem("AI Toolkit sent a job list that cannot be read.")
        # Not the UI's only_active: that answer may be five seconds old.
        return [r for r in rows if not active or r.get("status") in ACTIVE]

    def job(self, job_id: str) -> dict | None:
        check_job_id(job_id)
        row = self.read("/api/jobs", id=job_id)
        if row is not None and not (isinstance(row, dict) and row.get("id") == job_id):
            raise Problem("AI Toolkit sent a job that cannot be read.")
        return row

    # Requests that act: each is sent once

    def create_job(self, name: str, gpu_ids: str, config: dict) -> dict:
        """Add a job without starting it. Never sends an id: that would overwrite a job."""
        check_gpu_ids(gpu_ids)
        body = {"name": name, "gpu_ids": gpu_ids, "job_config": config}
        row = self._send("POST", "/api/jobs", body=body, acts=True)
        confirm(row, "name", name)
        if not (isinstance(row.get("id"), str) and re.fullmatch(JOB_ID, row["id"])):
            raise unconfirmed()
        return row

    def signal(
        self, job_id: str, action: Literal["start", "stop", "save_now", "sample_now"]
    ) -> None:
        check_job_id(job_id)
        if action not in SIGNALS:
            raise Problem("This action on a job is not permitted.")
        row = self._send("GET", f"/api/jobs/{job_id}/{action}", acts=True)
        confirm(row, "id", job_id)

    def run_queue(self, gpu_ids: str) -> None:
        """Let a queue run. It starts every job that waits in it, one after another."""
        check_gpu_ids(gpu_ids)
        row = self._send("GET", f"/api/queue/{gpu_ids}/start", acts=True)
        confirm(row, "gpu_ids", gpu_ids)

    # Transport

    def _send(
        self,
        method: str,
        path: str,
        *,
        params: dict | None = None,
        body: dict | None = None,
        acts: bool = False,
        timeout: float | None = None,
    ) -> Any:
        """Send one request and return its JSON. There is no retry, for reads neither.

        With acts, a reply that leaves the outcome open raises Uncertain instead of Problem.
        """
        unclear = Uncertain if acts else Problem
        status, data = self._exchange(
            method, path, params, encode(body), unclear, timeout
        )
        if status == 401:
            raise NeedsToken(
                "AI Toolkit asks for a token. Set ATK_TOKEN to its AI_TOOLKIT_AUTH value."
            )
        if status == 409:
            raise Problem("AI Toolkit already has a job with this name.")
        if status == 404:
            raise Problem("AI Toolkit did not find this (HTTP 404). It may be gone.")
        if 400 <= status < 500:
            raise Problem(f"AI Toolkit refused the request (HTTP {status}).")
        if status != 200:
            raise unclear(f"AI Toolkit answered with HTTP {status}. Check its web UI.")
        try:
            return json.loads(data)
        except (ValueError, RecursionError):
            raise unclear(
                "The answer is not from AI Toolkit's API. Check ATK_URL and the web UI."
            ) from None

    def _exchange(
        self, method, path, params, content, unclear, timeout
    ) -> tuple[int, bytes]:
        # None means no limit to httpx, so it must not be passed on.
        limit = httpx.USE_CLIENT_DEFAULT if timeout is None else timeout
        headers = {"Content-Type": "application/json"} if content is not None else None
        try:
            with self._http.stream(
                method,
                path,
                params=params,
                content=content,
                headers=headers,
                timeout=limit,
            ) as reply:
                data = bytearray()
                for chunk in reply.iter_bytes(65536):
                    data.extend(chunk)
                    if len(data) > RESPONSE_LIMIT:
                        raise unclear("AI Toolkit's answer is larger than 32 MiB.")
                return reply.status_code, bytes(data)
        except UNSENT:
            raise Problem(
                f"AI Toolkit does not answer at {self.url}. Start it or correct ATK_URL."
            ) from None
        except httpx.HTTPError:
            raise unclear(
                f"The connection to AI Toolkit at {self.url} was lost or timed out."
            ) from None


def encode(body: dict | None) -> bytes | None:
    if body is None:
        return None
    try:
        return json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
    except (TypeError, ValueError, RecursionError):
        raise Problem("This request holds a value that JSON cannot carry.") from None


def unconfirmed() -> Uncertain:
    return Uncertain(
        "AI Toolkit's answer does not confirm the action. Check its web UI."
    )


def confirm(row: Any, key: str, value: str):
    """The UI answers an action with the row it acted on; anything else confirms nothing."""
    if not isinstance(row, dict) or row.get(key) != value:
        raise unconfirmed()
