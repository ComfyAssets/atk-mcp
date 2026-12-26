"""The caption files of a dataset, as AI Toolkit's trainer finds them, and one careful write.

The trainer (FileItemDTO.load_caption, data_loader._scan_source) reads for each picture the file
with the same name and the dataset's caption extension, as UTF-8, whole. Pictures in sub-folders
count, a.jpg and a.png share a.txt, and a file that is not UTF-8 stops the training.
"""

import errno
import hashlib
import os
import secrets
import stat
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from pydantic import Field

from .client import Problem, Uncertain
from .datasets import OTHERS, PICTURES, scan
from .store import digest

CAPTION_LIMIT = 64 * 1024  # bytes
FOLDER_FLAGS = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
NO_LINK = getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
TAKEN = frozenset((*PICTURES, *OTHERS, ".safetensors", ".npz"))
CaptionExtension = Annotated[
    str,
    Field(
        pattern=r"^\.?[A-Za-z0-9]{1,16}$",
        description="The caption file extension that the job's dataset uses.",
    ),
]
ImageId = Annotated[
    str,
    Field(pattern=r"^img-[a-f0-9]{12}$", description="A picture from check_captions."),
]
EDITED = "A caption or the folder changed at the last moment, so it was not written."

NOT_SYNCED = (
    "A caption was replaced, but the disk did not confirm it. Check the disk: the change may be"
    " lost after a power cut."
)


@dataclass(frozen=True)
class Caption:
    """One caption file as it was read. mark changes when the file does; None: no file."""

    kind: str  # ok, missing, links, too_large, unreadable
    mark: str | None = None
    raw: bytes = b""

    @property
    def text(self) -> str | None:
        """Its text without a byte-order mark, or None when the trainer could not read it."""
        try:
            return self.raw.decode("utf-8-sig") if self.kind == "ok" else None
        except UnicodeDecodeError:
            return None


@dataclass(frozen=True)
class Look:
    """A dataset at one moment. All names are relative to the folder."""

    folder: Path
    pictures: dict[str, str]  # picture: its caption file
    captions: dict[str, Caption]
    linked_folders: int
    binding: dict  # what a plan compares, as JSON

    @property
    def images(self) -> dict[str, list[str]]:
        """The ids of the pictures that use each caption file."""
        found: dict[str, list[str]] = {}
        for picture, caption in self.pictures.items():
            found.setdefault(caption, []).append(image_id(picture))
        return found


def image_id(name: str) -> str:
    """A name for a picture that says nothing about it. The same file always has the same one."""
    return f"img-{hashlib.sha256(os.fsencode(name)).hexdigest()[:12]}"


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def extension(given: str) -> str:
    """The extension with its dot. A picture must never be read or written as a caption."""
    found = f".{given.lstrip('.')}"
    if found.lower() in TAKEN:
        raise Problem("caption_ext is the extension of another kind of file.")
    return found


def identity(folder: Path) -> list[int]:
    try:
        about = os.stat(folder, follow_symlinks=False)
    except OSError:
        raise Problem("The dataset folder cannot be read.") from None
    return [about.st_dev, about.st_ino]


@contextmanager
def opened(folder: Path, parts: list[str]) -> Iterator[int]:
    """A sub-folder, held open. No part of the way from the dataset's folder may be a link."""
    fd = os.open(folder, FOLDER_FLAGS | NO_LINK)
    try:
        for part in parts:
            outer, fd = fd, os.open(part, FOLDER_FLAGS | NO_LINK, dir_fd=fd)
            os.close(outer)
        yield fd
    finally:
        os.close(fd)


def sync(folder: Path) -> None:
    """Make the names in a folder last: a new file or folder is an entry in its parent."""
    with opened(folder, []) as fd:
        os.fsync(fd)


def read_at(fd: int, name: str, limit: int = CAPTION_LIMIT) -> Caption:
    """Read one file of an open folder. A link is not followed, and a pipe is not waited for."""
    try:
        file = os.open(name, os.O_RDONLY | NO_LINK, dir_fd=fd)
    except FileNotFoundError:
        return Caption("missing")
    except OSError as exc:
        kind = "links" if exc.errno == errno.ELOOP else "unreadable"
        return Caption(kind, kind)
    try:
        about = os.fstat(file)
        if not stat.S_ISREG(about.st_mode):
            return Caption("unreadable", "unreadable")
        with open(file, "rb", closefd=False) as source:
            raw = source.read(limit + 1)
    except OSError:
        return Caption("unreadable", "unreadable")
    finally:
        os.close(file)
    if len(raw) > limit:
        return Caption("too_large", f"{about.st_size} {about.st_mtime_ns}")
    return Caption("ok", sha(raw), raw)


def read(folder: Path, name: str, limit: int = CAPTION_LIMIT) -> Caption:
    *parents, last = name.split(os.sep)
    try:
        with opened(folder, parents) as fd:
            return read_at(fd, last, limit)
    except FileNotFoundError:
        return Caption("missing")
    except OSError:
        return Caption("unreadable", "unreadable")


def look(folder: Path, ext: str) -> Look:
    found, _, linked = scan(folder)
    pictures, sizes = {}, {}
    for path in found:
        name = os.path.relpath(path, folder)
        pictures[name] = os.path.splitext(name)[0] + ext
        try:
            about = os.stat(path)  # the trainer follows a linked picture
            sizes[name] = [about.st_size, about.st_mtime_ns]
        except OSError:
            sizes[name] = None
    captions = {name: read(folder, name) for name in sorted(set(pictures.values()))}
    binding = {
        "folder": identity(folder),
        "pictures": digest(sizes),
        "captions": {name: caption.mark for name, caption in captions.items()},
    }
    return Look(folder, pictures, captions, linked, binding)


def write(
    folder: Path, planned: list[int], name: str, before: str | None, raw: bytes | None
) -> None:
    """Replace one caption in one step, or remove it when raw is None.

    Only when the folder is still the planned one and the file is still as planned. Raises a
    Problem when it was not written, and Uncertain when the change may not outlast a power cut.
    """
    *parents, last = name.split(os.sep)

    def unchanged(fd: int) -> None:
        if identity(folder) != planned or read_at(fd, last).mark != before:
            raise Problem(EDITED)

    try:
        with opened(folder, parents) as fd:
            if raw is None:
                unchanged(fd)
                os.unlink(last, dir_fd=fd)
            else:
                replace_at(fd, last, raw, lambda: unchanged(fd))
            try:
                os.fsync(fd)
            except OSError:
                raise Uncertain(NOT_SYNCED) from None
    except OSError:
        raise Problem("A caption file could not be written.") from None


def replace_at(
    fd: int, name: str, raw: bytes, check: Callable[[], None] = lambda: None
) -> None:
    """Write beside the file, then rename. check runs last and raises to stop it."""
    # Hidden, so that neither the trainer nor the web UI takes it for a caption.
    temporary = f".atk-mcp-{secrets.token_hex(8)}"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | NO_LINK
    file = os.open(temporary, flags, 0o666, dir_fd=fd)
    try:
        with open(file, "wb") as target:
            target.write(raw)
            try:
                mode = os.stat(name, dir_fd=fd, follow_symlinks=False).st_mode
                os.fchmod(file, stat.S_IMODE(mode))
            except FileNotFoundError:
                pass  # a new caption gets the usual permissions
            target.flush()
            os.fsync(file)
        check()
        os.rename(temporary, name, src_dir_fd=fd, dst_dir_fd=fd)
    except BaseException:
        os.unlink(temporary, dir_fd=fd)
        raise
