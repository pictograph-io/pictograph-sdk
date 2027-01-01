"""What the tools' tests share: a platform that answers what a test says (``platform.py``), and a desk over it with a
home and a ledger of its own."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from pictograph.local import LocalHome
from pictograph.mcp._desk import Desk
from tests.unit.mcp.platform import platform


@pytest.fixture
def there() -> Any:
    return platform()


@pytest.fixture
def home(tmp_path: Path) -> LocalHome:
    return LocalHome(tmp_path / "home")


@pytest.fixture
def desk(there: Any, home: LocalHome, tmp_path: Path) -> Any:
    made = Desk(client=lambda: there, home=home, ledger=tmp_path / "spend.jsonl")
    yield made
    there.exports.delete.side_effect = None
    made.close()
