"""What the public repository's workflows import from the package is there to import.

They run on GitHub's machines after a release, never here: the wheel check went on importing ``REGISTRY`` after the agent
tools left in 1.70.35, and the public CI was red for every release from then to 1.70.40.
"""

import importlib
import re
from pathlib import Path

WORKFLOWS = Path(__file__).parents[2] / ".github" / "workflows"
IMPORT = re.compile(r"from (pictograph[\w.]*) import ([\w, ]+)")


def test_every_import_in_a_workflow_resolves() -> None:
    found = [
        (workflow.name, module, name.split(" as ")[0].strip())
        for workflow in sorted(WORKFLOWS.glob("*.yml"))
        for module, names in IMPORT.findall(workflow.read_text(encoding="utf-8"))
        for name in names.split(",")
    ]
    assert ("ci.yml", "pictograph", "Client") in found, "the wheel check imports the client"
    gone = [(w, f"{m}.{n}") for w, m, n in found if not hasattr(importlib.import_module(m), n)]
    assert gone == []
