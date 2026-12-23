"""``server.json``: this package's listing in the MCP registry (``.github/workflows/mcp-registry.yml`` publishes it with
each release, stamped with the release's version).

The registry takes the listing only if the package's PyPI page names it (the README's ``mcp-name`` comment), and a
client starts the server from what it says: ``uvx --with 'pictograph[mcp]' pictograph==<version> mcp``. These tests hold
both to this package.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import typer.main

from pictograph.cli._app import app

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - the 3.10 back-compat path
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[2]


def _listing() -> dict[str, Any]:
    return json.loads((ROOT / "server.json").read_text(encoding="utf-8"))


def _package() -> dict[str, Any]:
    (package,) = _listing()["packages"]
    return package


def test_the_packages_page_names_the_listing() -> None:
    (named,) = re.findall(
        r"<!-- mcp-name: (\S+) -->", (ROOT / "README.md").read_text(encoding="utf-8")
    )
    assert named == _listing()["name"] == "io.github.pictograph-io/pictograph"


def test_the_listing_fits_the_registry() -> None:
    listing = _listing()
    assert 1 <= len(listing["description"]) <= 100
    assert listing["version"] == _package()["version"], "one release"


def test_a_client_starts_our_server_with_its_extra() -> None:
    package = _package()
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert (package["registryType"], package["identifier"]) == ("pypi", project["name"])
    (extra,) = package["runtimeArguments"]
    assert (extra["name"], extra["value"]) == ("--with", "pictograph[mcp]")
    assert "mcp" in project["optional-dependencies"]
    (command,) = [a["value"] for a in package["packageArguments"]]
    served = typer.main.get_command(app).commands[command]  # type: ignore[attr-defined]
    budget = next(p for p in served.params if p.name == "budget")
    assert {v["name"] for v in package["environmentVariables"]} == {
        "PICTOGRAPH_API_KEY",
        budget.envvar,
    }
