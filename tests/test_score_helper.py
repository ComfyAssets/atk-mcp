"""The real score_helper.py, with small stand-ins for KikoTools, numpy and torch."""

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from children import child_environment
from conftest import picture
from PIL import Image

HELPER = Path(__file__).resolve().parents[1] / "src/atk_mcp/score_helper.py"

# A "face" is the picture's first pixel, and a black one has no face. Libraries talk too much.
NUMPY = """
float32 = "float32"
class Pixels:
    def __init__(self, image): self.size, self.first = image.size, image.getpixel((0, 0))
    def __truediv__(self, by): assert by == 255.0; return self
def asarray(image, dtype=None): assert image.mode == "RGB" and dtype == float32; return Pixels(image)
"""
TORCH = """
def from_numpy(pixels): return pixels
def device(name): assert name == "cpu"; return name
"""
LOGIC = """
import os, sys
MATCH, BORDERLINE, NO_FACE = 0.42, 0.36, -1.0
def open_session(path): return path
def talk(path):
    print("loading", path); print("loading", path, file=sys.stderr); os.system("echo " + path)
def FaceDetector(session): talk(session); open(session).close(); return session
def load_network(path): talk(path); open(path).close(); return path
def face_crops(images, detector):
    return [None if image.first == (0, 0, 0) else image.first for image in images]
def embed_face(net, crop, device):
    if crop == (1, 2, 3): raise ImportError("no cv2 in /secret/place")
    if crop == (3, 2, 1): raise RuntimeError("/secret/place")
    with open(net + ".count", "a") as f: f.write("x")
    length = sum(c * c for c in crop) ** 0.5
    return [c / length for c in crop]
def similarity_scores(references, faces):
    def dot(a, b): return sum(x * y for x, y in zip(a, b))
    return [max((sum(dot(f, r) for r in references) / len(references) for f in image),
                default=NO_FACE) for image in faces]
"""
RED, GREEN, BLACK = "#ff0000", "#00ff00", "#000000"


class Setup:
    def __init__(self, root: Path):
        self.root, self.source = root, root / "secret-source"
        package = self.source / "kikotools/tools/likeness_score"
        package.mkdir(parents=True)
        for folder in (package, package.parent, package.parent.parent):
            (folder / "__init__.py").touch()
        (package / "logic.py").write_text(LOGIC, "utf-8")
        (self.source / "numpy.py").write_text(NUMPY, "utf-8")
        (self.source / "torch.py").write_text(TORCH, "utf-8")
        self.detector, self.adaface = root / "secret-det", root / "secret-ada"
        self.detector.touch()
        self.adaface.touch()

    def pictures(self, prefix: str, colors) -> list[dict]:
        found = []
        for number, color in enumerate(colors):
            path = self.root / f"secret-{prefix}{number}.png"
            if color is None:
                path.write_bytes(b"not a picture")
            else:
                picture(path, color)
            found.append({"id": f"{prefix}{number}", "path": str(path)})
        return found

    def run(self, references, colors, **changes):
        request = {
            "source": str(self.source),
            "detector": str(self.detector),
            "adaface": str(self.adaface),
            "references": self.pictures("r", references),
            "images": self.pictures("s", colors),
        }
        return self.start(json.dumps(request | changes))

    def start(self, text: str) -> tuple[int, dict, str]:
        done = subprocess.run(
            [sys.executable, "-I", "-B", str(HELPER)],
            input=text,
            capture_output=True,
            encoding="utf-8",
            timeout=60,
            cwd=self.root,
            env=child_environment(),
        )
        for stream in (done.stdout, done.stderr):
            assert "secret" not in stream and str(self.root) not in stream
        return done.returncode, json.loads(done.stdout), done.stderr


@pytest.fixture
def setup(tmp_path):
    return Setup(tmp_path)


def test_it_scores_against_the_mean_of_the_references(setup):
    code, got, errors = setup.run([RED, RED, GREEN], [RED, GREEN, "#0000ff"])
    assert code == 0 and got["ok"] is True and errors == ""
    assert got["scores"] == pytest.approx({"s0": 2 / 3, "s1": 1 / 3, "s2": 0.0})
    assert got["lines"] == {"match": 0.42, "borderline": 0.36}
    assert got["unreadable"] == []
    # each reference against the two others: 0.5, 0.5 and 0
    assert got["references"] == {
        "used": 3,
        "no_face": 0,
        "unreadable": 0,
        "own_median": 0.5,
    }
    # one embedding per picture, also for the references
    assert (setup.root / "secret-ada.count").read_text("utf-8") == "x" * 6


def test_pictures_without_a_face_or_broken_are_counted(setup):
    code, got, _ = setup.run([RED, BLACK, None], [BLACK, None, RED])
    assert code == 0
    assert got["references"] == {
        "used": 1,
        "no_face": 1,
        "unreadable": 1,
        "own_median": None,
    }
    assert got["scores"] == {"s0": None, "s2": 1.0} and got["unreadable"] == ["s1"]


@pytest.mark.parametrize("references", [[], [BLACK], [None, BLACK]])
def test_no_reference_with_a_face(setup, references):
    code, got, _ = setup.run(references, [RED])
    assert code == 2 and got == {
        "ok": False,
        "error": "no_reference_faces",
        "kind": None,
    }


def test_a_photo_is_turned_as_its_camera_says_and_an_animation_is_refused(setup):
    path = setup.root / "secret-turned.jpg"
    photo = Image.new("RGB", (64, 32), RED)
    photo.paste(Image.new("RGB", (32, 32), GREEN), (0, 0))
    exif = Image.Exif()
    exif[0x0112] = 3  # upside down, so the first pixel is the last one
    photo.save(path, exif=exif, quality=100, subsampling=0)
    moving = setup.root / "secret-moving.webp"
    frames = [Image.new("RGB", (32, 32), GREEN)]
    Image.new("RGB", (32, 32), RED).save(moving, save_all=True, append_images=frames)
    images = [{"id": "a", "path": str(path)}, {"id": "b", "path": str(moving)}]
    _, got, _ = setup.run([RED], [], images=images)
    assert got["scores"]["a"] > 0.99 and got["unreadable"] == ["b"]


@pytest.mark.skipif(os.name == "nt", reason="needs links and named pipes")
def test_a_file_that_changed_since_it_was_chosen_is_not_read(setup):
    real, link = setup.root / "secret-real.png", setup.root / "secret-link.png"
    picture(real, RED)
    link.symlink_to(real)
    pipe, large = setup.root / "secret-pipe.png", setup.root / "secret-large.png"
    os.mkfifo(pipe)
    picture(large, RED)
    with large.open("r+b") as file:
        file.truncate(32 * 1024**2 + 1)  # still a picture for Pillow
    paths = {"link": link, "pipe": pipe, "large": large, "real": real}
    images = [{"id": name, "path": str(path)} for name, path in paths.items()]
    code, got, _ = setup.run([RED], [], images=images)
    assert code == 0 and got["scores"] == {"real": 1.0}
    assert got["unreadable"] == ["link", "pipe", "large"]


@pytest.mark.parametrize("text", ["", "not json", "[]", "{}", '{"images": 5}'])
def test_a_request_that_does_not_fit(setup, text):
    code, got, _ = setup.start(text)
    assert code == 2 and got["error"] == "bad_request"


def test_missing_parts_have_their_own_code(setup):
    _, got, errors = setup.run([RED], [RED], source=str(setup.root / "secret-gone"))
    assert got == {"ok": False, "error": "imports", "kind": "import error"}
    assert errors == "score_helper: imports (import error)\n"
    _, got, _ = setup.run([RED], [RED], adaface=str(setup.root / "secret-gone"))
    assert got == {"ok": False, "error": "models", "kind": "file missing"}


@pytest.mark.parametrize(
    ("color", "error", "kind"),
    [("#010203", "imports", "import error"), ("#030201", "scoring", "other")],
)
def test_a_failure_of_the_scoring_code_is_not_a_broken_picture(
    setup, color, error, kind
):
    code, got, _ = setup.run([RED], [color])
    assert code == 2 and got == {"ok": False, "error": error, "kind": kind}


def test_it_imports_nothing_heavy_or_ours_at_the_top():
    tree = ast.parse(HELPER.read_text("utf-8"))
    for node in ast.walk(tree):
        names = [a.name for a in node.names] if isinstance(node, ast.Import) else []
        if isinstance(node, ast.ImportFrom):
            assert node.level == 0
            names = [node.module]
        assert not any(name.startswith("atk_mcp") for name in names)
    top = {a.name for n in tree.body if isinstance(n, ast.Import) for a in n.names}
    assert top <= set(sys.stdlib_module_names)
