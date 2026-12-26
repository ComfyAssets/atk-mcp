"""The backup of a dataset's captions, made before a plan writes the first one.

ATK_STATE/<instance>/backups/<experiment>/ holds files/, a copy of every caption, and
manifest.json, which is written last: without it a backup is not complete.
"""

import json
import os
import re
from pathlib import Path

from .caption_files import Look, opened, read, replace_at, sha, sync
from .client import Problem

MANIFEST_LIMIT = 64 * 1024**2
SHA256 = re.compile(r"[a-f0-9]{64}")
FAILED = (
    "The backup of the captions could not be made, so nothing was written. Check ATK_STATE and"
    " the free disk space."
)
DAMAGED = "The backup of this run is missing or damaged, so nothing can be restored."
LINKED = "The backups folder in ATK_STATE is a link, so no backup can be made there."


def check_place(root: Path) -> None:
    if (root / "backups").is_symlink():
        raise Problem(LINKED)


def copied(look: Look) -> dict[str, bytes]:
    return {name: c.raw for name, c in look.captions.items() if c.kind == "ok"}


def size(look: Look) -> dict:
    """What a backup holds, for a plan and a record."""
    files = copied(look)
    return {"files": len(files), "bytes": sum(map(len, files.values()))}


def make_backup(root: Path, key: str, look: Look, body: dict) -> dict:
    """Copy the captions as they were just read, and check each copy."""
    check_place(root)
    place, files = root / "backups" / key, copied(look)
    try:
        place.parent.mkdir(mode=0o700, exist_ok=True)
        place.parent.chmod(0o700)
        place.mkdir(mode=0o700)
        # The state folder may be new as well. What we made is in a folder we can write to.
        for above in (place.parent, root, *root.parents):
            if os.access(above, os.W_OK):
                sync(above.resolve())
        made = {place}
        for name, raw in files.items():
            *parents, last = name.split(os.sep)
            folder = place
            for part in ("files", *parents):
                outer, folder = folder, folder / part
                if folder not in made:
                    folder.mkdir()
                    sync(outer)
                    made.add(folder)
            save(folder, last, raw)
            if read(place, f"files{os.sep}{name}").mark != sha(raw):
                raise Problem(FAILED)
        save(place, "manifest.json", json.dumps(manifest_for(body)).encode())
    except OSError:
        raise Problem(FAILED) from None
    return size(look)


def save(folder: Path, name: str, raw: bytes) -> None:
    with opened(folder, []) as fd:
        replace_at(fd, name, raw)
        os.fsync(fd)


def manifest_for(body: dict) -> dict:
    """What the backup of a plan holds. Only a caption that was read has a SHA-256 as its mark."""
    marks = body["binding"]["captions"]
    return {
        "dataset": body["dataset"],
        "caption_ext": body["caption_ext"],
        "files": {n: m for n, m in marks.items() if m and SHA256.fullmatch(m)},
        "changes": [
            {k: c[k] for k in ("file", "images", "before", "after")}
            for c in body["changes"]
        ],
    }


def check_backup(root: Path, key: str, body: dict) -> None:
    """Refuse a backup that is not exactly the one that this plan made."""
    found = read(root, os.sep.join(("backups", key, "manifest.json")), MANIFEST_LIMIT)
    try:
        manifest = json.loads(found.raw)
    except (ValueError, RecursionError):
        raise Problem(DAMAGED) from None
    if manifest != manifest_for(body):
        raise Problem(DAMAGED)
    # A caption that did not exist has no copy, and its mark is None on both sides.
    for change in body["changes"]:
        copy = read(root, os.sep.join(("backups", key, "files", change["file"])))
        if copy.mark != change["before"]:
            raise Problem(DAMAGED)


def earlier(root: Path, key: str, name: str, wanted: str) -> bytes:
    """The bytes a caption had before this run, checked."""
    found = read(root, os.sep.join(("backups", key, "files", name)))
    if found.mark != wanted:
        raise Problem(DAMAGED)
    return found.raw
