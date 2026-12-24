"""A stand-in for Docker running the Linux + CUDA engine's image (``fake_docker run ...``). It refuses what Docker refuses - a
folder mounted twice, one that is not there - and what a container could not do: open a file it was not given, write where it
may only read. Then it answers as the engine does.

    FAKE_DOCKER_SEEN    a file each run is said in, a JSON line each: its options, its mounts, its environment's names, its words
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

FLAGS = {"--rm", "-i", "--read-only"}


def refuse(message: str, code: int = 125) -> Any:
    sys.stderr.write(f"docker: Error response from daemon: {message}\n")
    sys.exit(code)


def say(line: dict[str, Any]) -> None:
    print(json.dumps(line), flush=True)


def main(argv: list[str]) -> int:
    words = argv[1:]
    options: dict[str, list[str]] = {}
    while words and words[0].startswith("-"):
        name = words.pop(0)
        options.setdefault(name, []).append("" if name in FLAGS else words.pop(0))
    image, engine = words[0], words[1:]
    mounts: dict[Path, bool] = {}  # where: may it be written
    for text in options.get("--mount", []):
        fields = dict(f.partition("=")[::2] for f in text.split(","))
        if fields["type"] != "bind":
            continue
        where = Path(fields["dst"])
        if where in mounts:
            refuse(f"Duplicate mount point: {where}")
        if not Path(fields["src"]).exists():
            refuse(f"invalid mount config: bind source path does not exist: {fields['src']}")
        mounts[where] = "readonly" not in fields
    named = {e.partition("=")[0] for e in options.get("-e", [])}
    with Path(os.environ["FAKE_DOCKER_SEEN"]).open("a") as seen:
        said = {
            "options": options,
            "image": image,
            "words": engine,
            "env": sorted(named),
            "argv": argv,
        }
        seen.write(json.dumps(said) + "\n")

    def given(path: Path, *, write: bool = False) -> bool:
        return any(
            (path == m or m in path.parents) and (may or not write) for m, may in mounts.items()
        )

    if engine[0] == "compile":
        from tests.unit.local import fake_compiler

        asked = json.load(sys.stdin)
        if "deployment" in asked:
            say({"type": "compiled", **fake_compiler.deployment(asked["deployment"])})
        elif asked["graph"].get("broken"):
            say({"type": "error", "message": "the compiler could not read this graph"})
            return 1
        else:
            say(
                {
                    "type": "compiled",
                    **fake_compiler.compile_workflow(asked["graph"], asked["models"]),
                }
            )
        return 0
    if engine[0] == "frame":
        source = os.environ["PICTOGRAPH_LOCAL_SOURCE"] if "PICTOGRAPH_LOCAL_SOURCE" in named else ""
        out = Path(engine[engine.index("--out") + 1])
        if not source or not ("://" in source or given(Path(source))):
            say({"type": "error", "message": f"{source or 'no source'}: no such file"})
            return 1
        if source.endswith("/away"):
            say({"type": "error", "message": f"{source}: it ended before its first frame"})
            return 1
        if not given(out, write=True):
            say({"type": "error", "message": f"{out}: read-only file system"})
            return 1
        out.write_bytes(b"\xff\xd8a frame of " + source.encode())
        say({"type": "frame", "width": 1280, "height": 720, "bytes": 1})
        return 0
    refuse(f"no stand-in for {engine[0]}")
    return 125


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
