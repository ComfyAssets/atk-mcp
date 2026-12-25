"""The environment for programs that a test starts."""

import os


def child_environment() -> dict[str, str]:
    """PATH and what Windows needs to start a program; nothing of the user's own settings."""
    kept = ("PATH", "SYSTEMROOT", "TEMP", "TMP")
    return {name: os.environ[name] for name in kept if name in os.environ}
