"""A value the platform adds after this SDK was released is read as itself, never refused.

An answer's field that names one of a list - a run's status, a model's task, a member's role -
lists the values known when the SDK was released. While that list was closed, one row holding a
newer value failed the whole call: one training run of a new pipeline made ``training.list()``
raise for everybody in its organization. So such a field is ``KnownValues | str``: an editor still
completes the known ones, and any other string reads as itself. What a caller SENDS stays closed:
a typo is refused before it is sent.
"""

from __future__ import annotations

import enum
import importlib
import inspect
import pkgutil
import typing
from types import UnionType
from typing import TYPE_CHECKING, Any, Literal

import pytest
from pydantic import BaseModel

import pictograph
from pictograph import AsyncClient, Client

if TYPE_CHECKING:
    from collections.abc import Callable

    from pytest_httpx import HTTPXMock

BASE = "https://api.test.local"
LATER = "added-after-this-release"
ORG = "0a111111-2222-3333-4444-555566667777"
AT = "2026-01-01T00:00:00Z"

#: The one list an answer keeps closed, and why.
CLOSED_ON_PURPOSE = {
    ("LocalBundle", "kind"): "a bundle is run on this device, from a folder named by its kind",
}


def closed(annotation: Any) -> bool:
    """Whether a list of values stands in this annotation with no ``str`` beside it."""
    origin, args = typing.get_origin(annotation), typing.get_args(annotation)
    if origin is Literal or (inspect.isclass(annotation) and issubclass(annotation, enum.Enum)):
        return True
    if origin in (typing.Union, UnionType) and str in args:
        args = tuple(a for a in args if typing.get_origin(a) is not Literal)
    return any(closed(a) for a in args)


def answer_models() -> set[type[BaseModel]]:
    """Every model an answer is read into: the ones that pass over a field they do not know."""
    found: set[type[BaseModel]] = set()
    for module in pkgutil.walk_packages(pictograph.__path__, "pictograph."):
        if module.name.startswith(("pictograph.models", "pictograph.resources")):
            for _, one in inspect.getmembers(importlib.import_module(module.name), inspect.isclass):
                if issubclass(one, BaseModel) and one.model_config.get("extra") == "ignore":
                    found.add(one)
    return found


@pytest.mark.parametrize(
    ("annotation", "is_closed"),
    [
        (Literal["a", "b"], True),
        (Literal["a", "b"] | None, True),
        (list[Literal["a"]], True),
        (dict[str, Literal["a"]], True),
        (Literal["a"] | str, False),
        (Literal["a"] | str | None, False),
        (list[Literal["a"] | str], False),
        (str | None, False),
        (enum.Enum("Kind", "a b"), True),
    ],
)
def test_the_search_tells_a_closed_list_from_an_open_one(annotation: Any, is_closed: bool) -> None:
    assert closed(annotation) is is_closed


def test_no_answer_is_held_to_a_closed_list() -> None:
    models = answer_models()
    assert len(models) > 150  # it looked
    found = {
        (one.__name__, name)
        for one in models
        for name, field in one.model_fields.items()
        if closed(field.annotation)
    }
    assert found == set(CLOSED_ON_PURPOSE), "write `KnownValues | str` for a field an answer fills"


def _row(**more: Any) -> dict[str, Any]:
    return {"id": "1", "name": "one", "organization_id": ORG, "created_at": AT, **more}


#: What a call answers with, the call, and the values it must hand over as they came.
READS: dict[str, tuple[dict[str, Any], Callable[[Any], Any], Callable[[Any], list[Any]]]] = {
    "training runs": (
        {"data": [_row(pipeline_type=LATER, status=LATER, gpu_type=LATER)]},
        lambda c: c.training.list(),
        lambda rows: [rows[0].pipeline_type, rows[0].status, rows[0].gpu_type],
    ),
    "models": (
        {
            "data": [
                _row(model_type=LATER, status=LATER, precision=LATER, visibility=LATER)
                | {"updated_at": AT}
            ]
        },
        lambda c: c.models.list(),
        lambda rows: [
            rows[0].model_type,
            rows[0].status,
            rows[0].precision,
            rows[0].visibility,
        ],
    ),
    "members": (
        {"members": [{"id": "1", "user_id": "u", "role": LATER, "joined_at": AT}]},
        lambda c: c.organizations.list_members(),
        lambda rows: [rows[0].role],
    ),
    "deployments": (
        {
            "deployments": [
                _row(model_id="m", status=LATER, compute_type=LATER)
                | {"min_containers": 0, "max_containers": 1, "scaledown_window": 60}
            ]
        },
        lambda c: c.deployments.list(),
        lambda rows: [rows[0].status, rows[0].compute_type],
    ),
    "exports": (
        {"data": [_row(dataset_name="d", project_id="p", format=LATER, status=LATER)]},
        lambda c: c.exports.list(),
        lambda rows: [rows[0].format, rows[0].status],
    ),
    "workflows": (
        {"workflows": [_row(status=LATER, updated_at=AT)]},
        lambda c: c.workflows.list(),
        lambda rows: [rows[0].status],
    ),
    "images": (
        {"data": [_row(filename="a.jpg", image_url="https://cdn/x", status=LATER, split=LATER)]},
        lambda c: c.images.list("road-signs"),
        lambda rows: [rows[0].status, rows[0].split],
    ),
}


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.parametrize("what", sorted(READS))
def test_a_list_holding_a_value_from_later_is_read(httpx_mock: HTTPXMock, what: str) -> None:
    answer, call, values = READS[what]
    httpx_mock.add_response(method="GET", json=answer)
    with Client(api_key="pk_live_test", base_url=BASE, max_retries=0) as client:
        read = values(call(client))
    assert read and all(value == LATER for value in read)


@pytest.mark.anyio
@pytest.mark.parametrize("what", sorted(READS))
async def test_and_by_the_async_client(httpx_mock: HTTPXMock, what: str) -> None:
    answer, call, values = READS[what]
    httpx_mock.add_response(method="GET", json=answer)
    async with AsyncClient(api_key="pk_live_test", base_url=BASE, max_retries=0) as client:
        read = values(await call(client))
    assert read and all(value == LATER for value in read)


def test_a_wait_goes_on_past_a_status_it_does_not_know(httpx_mock: HTTPXMock) -> None:
    """A status from later is not an end: only the ones this SDK knows as ends are."""
    for status in (LATER, "completed"):
        httpx_mock.add_response(
            method="GET", json={"data": _row(pipeline_type="yolox", status=status)}
        )
    with Client(api_key="pk_live_test", base_url=BASE, max_retries=0) as client:
        done = client.training.wait_for_completion("one", sleep=lambda _: None)
    assert done.status == "completed" and len(httpx_mock.get_requests()) == 2


def test_what_a_caller_sends_is_still_checked() -> None:
    """A typo is caught by the editor and the type checker, where an answer's list would let it through."""
    from pictograph.resources.images import Images
    from pictograph.resources.training import Training

    names = vars(importlib.import_module("pictograph.models.image")) | {"Literal": Literal}
    split = inspect.signature(Images.set_split).parameters["split"].annotation
    pipeline = inspect.signature(Training.create).parameters["pipeline_type"].annotation
    assert closed(eval(split, names))  # noqa: S307 - our own annotation, a string at runtime
    assert closed(eval(pipeline, vars(importlib.import_module("pictograph.models.training"))))  # noqa: S307
