"""A deployment's or workflow endpoint's ``pk_deploy_`` token is read from ``PICTOGRAPH_DEPLOY_TOKEN`` (team board #87).

Found walking the paid path as a customer (2026-11-28): ``deployments predict`` / ``stream`` took the token only as
``--token`` on the command line, so it landed in shell history and every process listing, and it is shown once. The
account key reads ``PICTOGRAPH_API_KEY`` and a connector's source key ``PICTOGRAPH_SOURCE_KEY``; every command that
takes the token now reads it the same way, from the variable the platform's own snippets already name.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from PIL import Image
from typer.main import get_command
from typer.testing import CliRunner

from pictograph.cli._app import app
from pictograph.cli._errors import ExitCode

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pytest_httpx import HTTPXMock

ENV = "PICTOGRAPH_DEPLOY_TOKEN"
ENDPOINT = "https://infer.test/dep-1/predict"
TAKES_THE_TOKEN = {
    ("deployments", "predict"),
    ("deployments", "stream"),
    ("workflows", "stream"),
    ("workflows", "watch"),
}


def _commands(group: Any, path: tuple[str, ...] = ()) -> Iterator[tuple[tuple[str, ...], Any]]:
    for name, command in sorted(getattr(group, "commands", {}).items()):
        yield (*path, name), command
        yield from _commands(command, (*path, name))


def _token_option(command: Any) -> Any:
    found = [p for p in command.params if "--token" in getattr(p, "opts", ())]
    return found[0] if found else None


def test_every_command_that_takes_the_token_reads_it_from_the_environment() -> None:
    takes = {
        path: _token_option(cmd) for path, cmd in _commands(get_command(app)) if _token_option(cmd)
    }
    assert set(takes) == TAKES_THE_TOKEN, (
        "a command that takes --token: give it the variable and list it here"
    )
    for path, option in takes.items():
        assert option.envvar == ENV, " ".join(path)
        assert option.required, f"{' '.join(path)}: still required - from the flag or the variable"
        assert ENV in (option.help or ""), f"{' '.join(path)}: its help names the variable"


@pytest.fixture
def run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    monkeypatch.delenv(
        "PICTOGRAPH_API_KEY", raising=False
    )  # the deployment's token alone authorizes a call
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    Image.new("RGB", (32, 24), (90, 96, 104)).save(tmp_path / "a.png")
    runner = CliRunner()
    return lambda *args: runner.invoke(
        app, ["deployments", "predict", "dep", "a.png", "--endpoint", ENDPOINT, *args]
    )


def _answers(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(
        method="POST", url=ENDPOINT, json={"model_type": "object_detection", "predictions": []}
    )


def _bearer(httpx_mock: HTTPXMock) -> str:
    (request,) = httpx_mock.get_requests()
    return str(request.headers["authorization"])


def test_predict_sends_the_token_from_the_environment(
    run: Any, httpx_mock: HTTPXMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ENV, "pk_deploy_from_env")
    _answers(httpx_mock)
    res = run()
    assert res.exit_code == 0, res.output
    assert _bearer(httpx_mock) == "Bearer pk_deploy_from_env"


def test_a_token_on_the_command_line_still_wins(
    run: Any, httpx_mock: HTTPXMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ENV, "pk_deploy_from_env")
    _answers(httpx_mock)
    res = run("--token", "pk_deploy_from_flag")
    assert res.exit_code == 0, res.output
    assert _bearer(httpx_mock) == "Bearer pk_deploy_from_flag"


def test_with_neither_the_token_is_asked_for_by_both_its_names(run: Any) -> None:
    res = run()
    assert res.exit_code == ExitCode.INVALID
    assert "Missing option '--token'" in res.output and ENV in res.output
