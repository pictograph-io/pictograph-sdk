"""A bulk call is sent the names its caller gave, in one request, and answers in them (B736).

Core turns the names into rows (since 2027-01-01 on every bulk route), so a client that looked them up first did it
twice, in a listing of its own, and answered in ids its caller had never seen. One rule holds on both clients: what the
organization does not have is in ``not_found``, and the rest is done.
"""

from __future__ import annotations

import inspect
import json
from typing import Any

import pytest
from pytest_httpx import HTTPXMock

from pictograph import AsyncClient, Client
from pictograph.exceptions import ValidationError

BASE = "https://api.test.local"
API = f"{BASE}/api/v1/developer"
AN_ID = "0b9c8d7e-1111-2222-3333-444455556666"

# (resource, method, its path, the words' field, what goes along with the names)
CALLS = [
    ("models", "bulk_delete", "models/bulk-delete", "models", {}),
    ("exports", "bulk_delete", "exports/bulk-delete", "exports", {"dataset": "road signs"}),
    ("training", "bulk_cancel", "training/bulk-cancel", "runs", {}),
    ("workflows", "bulk_delete", "workflows/bulk-delete", "workflows", {}),
    ("deployments", "bulk_pause", "deployments/bulk-pause", "deployments", {}),
    ("deployments", "bulk_resume", "deployments/bulk-resume", "deployments", {}),
    ("deployments", "bulk_delete", "deployments/bulk-delete", "deployments", {}),
]
NAMED = [f"{resource}.{method}" for resource, method, *_ in CALLS]
SENT = ['Dock "B", night', AN_ID, "nobody"]


@pytest.mark.anyio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(("resource", "method", "path", "field", "more"), CALLS, ids=NAMED)
async def test_names_go_out_as_they_are_and_come_back(
    httpx_mock: HTTPXMock,
    anyio_backend: str,
    asynchronous: bool,
    resource: str,
    method: str,
    path: str,
    field: str,
    more: dict[str, Any],
) -> None:
    httpx_mock.add_response(
        method="POST",
        url=f"{API}/{path}",
        json={"success": True, "succeeded": SENT[:2], "not_found": SENT[2:], "count": 2},
    )
    options: Any = {"api_key": "pk_live_test", "base_url": BASE, "max_retries": 0}
    if asynchronous:
        async with AsyncClient(**options) as client:
            result = await getattr(getattr(client, resource), method)(SENT, **more)
    else:
        with Client(**options) as client:
            result = getattr(getattr(client, resource), method)(SENT, **more)

    (request,) = httpx_mock.get_requests()  # one: nothing is looked up first
    assert json.loads(request.content) == {field: SENT, **more}
    assert (result.succeeded, result.not_found, result.count) == (SENT[:2], SENT[2:], 2)


def test_exports_by_id_need_no_dataset(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(json={"succeeded": [AN_ID], "not_found": [], "count": 1})
    with Client(api_key="pk_live_test", base_url=BASE) as client:
        client.exports.bulk_delete([AN_ID])
    assert json.loads(httpx_mock.get_requests()[0].content) == {"exports": [AN_ID]}


def test_an_exports_name_without_its_dataset_is_refused_in_cores_words(
    httpx_mock: HTTPXMock,
) -> None:
    words = "An export's name is its dataset's own: name the dataset too, in 'dataset'."
    httpx_mock.add_response(status_code=400, json={"detail": words})
    with (
        Client(api_key="pk_live_test", base_url=BASE, max_retries=0) as client,
        pytest.raises(ValidationError, match="name the dataset too"),
    ):
        client.exports.bulk_delete(["v1"])


@pytest.mark.parametrize(("resource", "method"), [(r, m) for r, m, *_ in CALLS], ids=NAMED)
def test_the_help_speaks_of_names(resource: str, method: str) -> None:
    for client in (Client, AsyncClient):
        with_help = getattr(type(getattr(client(api_key="pk_live_test"), resource)), method)
        words = inspect.getdoc(with_help) or ""
        assert "UUID" not in words and " id " not in words and " ids " not in words, words
        assert "name" in words, words
