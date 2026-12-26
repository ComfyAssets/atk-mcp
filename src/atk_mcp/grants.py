"""Execution grants: which operations the local ATK_ENABLE policy allows."""

import os

NAMES = frozenset(
    {"train_create", "train_start", "train_save", "train_stop", "captions"}
)
# The grant that each operation of a plan needs.
GRANTS = {
    "create": "train_create",
    "start": "train_start",
    "save_now": "train_save",
    "sample_now": "train_save",
    "stop": "train_stop",  # also when it saves first
    "edit_captions": "captions",
    "restore_captions": "captions",
}


def enabled() -> set[str]:
    return set(os.getenv("ATK_ENABLE", "").split(",")) & NAMES
