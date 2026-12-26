"""Stands in for score_helper.py: started the same way, it answers from a table.

ATK_SCORE_SOURCE holds the table: table.json has a score for "<step>_<prompt>" (null means no
face, "unreadable" a broken file), or for "<job's name>/<step>_<prompt>" when there are several
jobs, "mode" for a way to fail, and "reply" for changes to the
answer. The request is kept beside it.
"""

import json
import os
import re
import sys
import time
from pathlib import Path

request = json.load(sys.stdin)
source = Path(request["source"])
table = json.loads((source / "table.json").read_text("utf-8"))
seen = {
    "request": request,
    "isolated": sys.flags.isolated,
    "environment": dict(os.environ),
}
(source / "seen.json").write_text(json.dumps(seen), "utf-8")

mode = table.get("mode")
print("a library's words about /secret/place", file=sys.stderr)
if mode == "hang":
    time.sleep(60)
elif mode == "flood":
    while True:
        sys.stdout.write("x" * 65536)
elif mode == "garbage":
    print("Traceback: /secret/place/photo.jpg")
elif mode == "exit":
    sys.exit(7)
elif mode:
    print(json.dumps({"ok": False, "error": mode, "kind": table.get("kind")}))
    sys.exit(2)
else:
    scores, unreadable = {}, []
    for image in request["images"]:
        step, prompt = re.search(r"__(\d+)_(\d+)\.", image["path"]).groups()
        cell = f"{int(step)}_{int(prompt)}"
        own = f"{Path(image['path']).parent.parent.name}/{cell}"
        score = table["scores"].get(own, table["scores"].get(cell, 0.1))
        if score == "unreadable":
            unreadable.append(image["id"])
        else:
            scores[image["id"]] = score
    reply = {
        "ok": True,
        "references": {
            "used": len(request["references"]),
            "no_face": 0,
            "unreadable": 0,
            "own_median": 0.712,
        },
        "lines": {"match": 0.42, "borderline": 0.36},
        "scores": scores,
        "unreadable": unreadable,
    }
    print(json.dumps(reply | table.get("reply", {})))
