"""Face similarities for score_samples, run by the person's own Python (ATK_SCORE_PYTHON -I).

Imports nothing from atk_mcp: that Python does not have it, and atk_mcp has no face packages.
The scoring is KikoTools' own, from a checkout. Reads one JSON request from stdin:

    {"source": "<KikoTools checkout>", "detector": "<file>", "adaface": "<file>",
     "references": [{"id": "<opaque>", "path": "<picture>"}, ...], "images": [the same]}

and writes one JSON answer to stdout: a similarity for each image id (null without a face), the
ids that could not be read, counts for the references, and KikoTools' own lines. A failure is
{"ok": false, "error": "<code>", "kind": "<a label of KINDS, or other>"}. No path, file name or embedding
leaves this program, also not on stderr. It uses the CPU only and writes no file.
"""

import io
import json
import os
import stat
import statistics
import sys

FORMATS = ("JPEG", "PNG", "WEBP")
FILE_LIMIT = 32 * 1024**2  # bytes
PIXEL_LIMIT = 64 * 1024**2  # a small file can hold a huge picture
# What is said about an exception, by its class name. Never its own words.
KINDS = {
    "ImportError": "import error",
    "ModuleNotFoundError": "import error",
    "FileNotFoundError": "file missing",
    "NoSuchFile": "file missing",  # onnxruntime
    "MemoryError": "out of memory",
    "OutOfMemoryError": "out of memory",  # torch
}


class Failure(Exception):
    """A fixed code, and a fixed label for what caused it."""

    def __init__(self, code, cause=None):
        super().__init__(code)
        self.code = code
        self.kind = KINDS.get(type(cause).__name__, "other") if cause else None


class Unreadable(Exception):
    """This picture cannot be used. The others can."""


def content(path):
    """The bytes of a plain file. It may have been replaced since its path was chosen."""
    # Not a link, and no waiting for a pipe. Windows has neither flag.
    flags = getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0) | flags)
    with open(descriptor, "rb") as file:
        about = os.fstat(descriptor)
        if not stat.S_ISREG(about.st_mode) or about.st_size > FILE_LIMIT:
            raise Unreadable
        data = file.read(FILE_LIMIT + 1)
    if len(data) > FILE_LIMIT:
        raise Unreadable
    return data


class Scorer:
    """KikoTools' face detector and embedding network, on the CPU."""

    def __init__(self, source, detector, adaface):
        sys.path.insert(0, source)
        try:
            import numpy
            import torch
            from kikotools.tools.likeness_score import logic
            from PIL import Image, ImageOps
        except Exception as exc:
            raise Failure("imports", exc) from None
        self.numpy, self.torch, self.logic = numpy, torch, logic
        self.image, self.turned = Image, ImageOps.exif_transpose
        try:
            self.detector = logic.FaceDetector(logic.open_session(detector))
            self.network = logic.load_network(adaface)
        except ImportError as exc:
            raise Failure("imports", exc) from None
        except Exception as exc:
            raise Failure("models", exc) from None

    def picture(self, path):
        """The picture as the node gets it: H x W x RGB, 0..1, turned as its camera says."""
        try:
            with self.image.open(io.BytesIO(content(path)), formats=FORMATS) as found:
                # A phone's MPO photo holds a second view and counts as animated.
                moving = getattr(found, "is_animated", False) and found.format != "MPO"
                if moving or found.width * found.height > PIXEL_LIMIT:
                    raise Unreadable
                image = self.turned(found).convert("RGB")
        except Exception:  # Pillow raises many kinds for a broken file
            raise Unreadable from None
        pixels = self.numpy.asarray(image, dtype=self.numpy.float32) / 255.0
        return self.torch.from_numpy(pixels)

    def embedding(self, path):
        """The unit embedding of the picture's largest face, or None without a face."""
        picture = self.picture(path)
        try:
            crop = self.logic.face_crops([picture], self.detector)[0]
            if crop is None:
                return None
            device = self.torch.device("cpu")
            return self.logic.embed_face(self.network, crop, device)
        except ImportError as exc:  # KikoTools loads some packages at first use
            raise Failure("imports", exc) from None
        except Exception as exc:
            raise Failure("scoring", exc) from None

    def similarity(self, references, face):
        return float(self.logic.similarity_scores(references, [[face]])[0])

    def own_median(self, references):
        """The median similarity of each reference to all others, or None for fewer than two."""
        if len(references) < 2:
            return None
        return statistics.median(
            self.similarity(references[:i] + references[i + 1 :], face)
            for i, face in enumerate(references)
        )


def embeddings(scorer, items):
    """The faces by id, None without a face, and the ids of pictures that cannot be read."""
    faces, unreadable = {}, []
    for name, path in items:
        try:
            faces[name] = scorer.embedding(path)
        except Unreadable:
            unreadable.append(name)
    return faces, unreadable


def checked(request):
    """The request's five values. The pictures become pairs of id and path."""
    try:
        texts = [request[name] for name in ("source", "detector", "adaface")]
        lists = [
            [(item["id"], item["path"]) for item in request[name]]
            for name in ("references", "images")
        ]
        values = texts + [value for pairs in lists for pair in pairs for value in pair]
        if not all(isinstance(value, str) for value in values):
            raise TypeError
    except Exception as exc:
        raise Failure("bad_request", exc) from None
    return texts + lists


def answer(request):
    source, detector, adaface, references, images = checked(request)
    scorer = Scorer(source, detector, adaface)
    faces, broken = embeddings(scorer, references)
    used = [face for face in faces.values() if face is not None]
    if not used:
        raise Failure("no_reference_faces")
    found, unreadable = embeddings(scorer, images)
    return {
        "ok": True,
        "references": {
            "used": len(used),
            "no_face": len(faces) - len(used),
            "unreadable": len(broken),
            "own_median": scorer.own_median(used),
        },
        "lines": {
            "match": float(scorer.logic.MATCH),
            "borderline": float(scorer.logic.BORDERLINE),
        },
        "scores": {
            name: None if face is None else scorer.similarity(used, face)
            for name, face in found.items()
        },
        "unreadable": unreadable,
    }


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    # Libraries print, also paths. Only this program writes to the real stdout and stderr.
    reply, notes = os.dup(1), os.dup(2)
    silent = os.open(os.devnull, os.O_WRONLY)
    os.dup2(silent, 1)
    os.dup2(silent, 2)
    try:
        try:
            request = json.loads(sys.stdin.read())
        except ValueError as exc:
            raise Failure("bad_request", exc) from None
        result = json.dumps(answer(request), allow_nan=False)
        code = 0
    except Exception as exc:
        failure = exc if isinstance(exc, Failure) else Failure("scoring", exc)
        found = {"ok": False, "error": failure.code, "kind": failure.kind}
        result, code = json.dumps(found), 2
        with os.fdopen(notes, "w", encoding="utf-8") as out:
            out.write(f"score_helper: {failure.code} ({failure.kind})\n")
    with os.fdopen(reply, "w", encoding="utf-8") as out:
        out.write(result)
    sys.exit(code)


if __name__ == "__main__":
    main()
