"""Execution grants: which operations the local ATK_ENABLE policy allows."""

import os

NAMES = frozenset({"train_create", "train_start", "train_save", "train_stop"})


def enabled() -> set[str]:
    return set(os.getenv("ATK_ENABLE", "").split(",")) & NAMES
