"""`pip install pictograph` brings the library and the `pictograph` script, but not what the script runs on (its `[cli]` extra):
it says so in one line, never a traceback - whichever of its three roots a command belongs to."""

from __future__ import annotations

import subprocess
import sys

import pytest

#: A Python in which the extra's packages cannot be imported, and the script run in it.
_WITHOUT = """
import sys
for name in ("typer", "rich", "tomli"):
    sys.modules[name] = None
from pictograph.cli._entry import main
sys.exit(main(sys.argv[1:]))
"""


@pytest.mark.parametrize("words", [["models", "list"], ["local", "ui"], ["mcp"], []])
def test_the_script_says_what_to_install_when_its_extra_is_missing(words: list[str]) -> None:
    ran = subprocess.run(
        [sys.executable, "-c", _WITHOUT, *words], capture_output=True, text=True, check=False
    )
    assert ran.returncode == 1
    assert 'pip install "pictograph[cli]"' in ran.stderr and "Traceback" not in ran.stderr


def test_another_module_that_is_missing_is_never_called_the_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pictograph.cli import _entry

    def broken(_args: list[str]) -> int:
        raise ModuleNotFoundError("No module named 'pictograph.gone'", name="pictograph.gone")

    monkeypatch.setattr(_entry, "_run", broken)
    with pytest.raises(ModuleNotFoundError, match="gone"):
        _entry.main(["models"])
