"""This device's license (E3), the SDK's half: the pure-Python Ed25519 verifier held to the platform's vectors (the same
every verifier passes), the check's states in their one order, ``pictograph local device enroll | status | remove``
against the platform's routes (mocked: nothing reaches a network, and offline nothing is even asked), doctor's
``device`` row, the device's folder named to every engine, and a home kept by SDK 1.69.246 (its engine called
``apple``) made this one's. LOCKSTEP the engines' ``LicenseTests.swift`` and ``test_license.py``."""

from __future__ import annotations

import json
import stat
from pathlib import Path
from typing import Any

import httpx
import pytest
from pytest_httpx import HTTPXMock
from typer.testing import CliRunner

from pictograph import Client
from pictograph.cli._app import app
from pictograph.cli._errors import ExitCode
from pictograph.exceptions import PaymentRequiredError
from pictograph.local import LocalHome, _device, _engine, _license
from pictograph.local._errors import LocalConflictError, LocalNotFoundError

DATA = Path(__file__).resolve().parent / "data" / "local_license_vectors.json"
VECTORS = json.loads(DATA.read_text())
LICENSE = {
    "payload": VECTORS["licenses"][0]["payload"],
    "signature": VECTORS["licenses"][0]["signature"],
}
OWN_KEY = LICENSE["payload"]["device_key"]
DEVICE_ID = LICENSE["payload"]["device"]
BASE = "https://api.test.local"
ENROLL = (
    "Outputs and heartbeats need this device's license: run `pictograph local device enroll` (first 10 devices "
    "free, $9.99 a month for each additional device)."
)


@pytest.fixture
def device(monkeypatch: pytest.MonkeyPatch) -> str:
    """This test's device: licenses verify with the vectors' TEST key (never the production one), its own hardware key
    is the first vector's, and it is a Mac with Apple silicon that runs the engine (conftest's Mac, wherever the suite
    runs), whose engine says 0.1.4."""
    monkeypatch.setattr(_license, "PUBLIC_KEY", VECTORS["public_key"])
    monkeypatch.setattr(_device, "device_key", lambda: OWN_KEY)
    monkeypatch.setattr(_device, "this_platform", lambda: "silicon")
    monkeypatch.setattr(_device, "engine_version", lambda _platform: "0.1.4")
    monkeypatch.setattr(_engine, "silicon_problem", lambda: None)
    return OWN_KEY


def enrolled(
    home: LocalHome, *, license_: dict[str, Any] = LICENSE, status: str | None = "active"
) -> Path:
    """``home``'s device folder as `device enroll` leaves it."""
    folder = _device.make_folder(home)
    (folder / "device.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "id": DEVICE_ID,
                "name": "studio",
                "org": LICENSE["payload"]["org"],
                "device_key": OWN_KEY,
                "platform": "silicon",
                "token": "pk_device_test-token",
                "license": license_,
                "api": BASE,
                "enrolled_at": "2026-12-05T12:00:00Z",
            }
        )
    )
    if status is not None:
        _device.write_status(folder, status, "enroll")
    return folder


def check(
    home: LocalHome, key: str | None = OWN_KEY, platform: str | None = "silicon"
) -> _device.LicenseCheck:
    return _device.check(_device.folder(home), device_key=key, platform=platform)


# ------------------------------------------------------------------------------------------------- the verifier


@pytest.mark.parametrize("vector", VECTORS["licenses"])
def test_every_vector_verifies_and_its_canonical_bytes_are_the_platforms(
    vector: dict[str, Any],
) -> None:
    assert _license.canonical_bytes(vector["payload"]).decode() == vector["canonical"]
    found = _license.verify(
        {"payload": vector["payload"], "signature": vector["signature"]},
        VECTORS["public_key"],
        device_key=vector["payload"]["device_key"],
    )
    assert found == vector["payload"]


@pytest.mark.parametrize("vector", VECTORS["tampered"], ids=lambda v: v["changed"])
def test_every_tampered_license_is_refused(vector: dict[str, Any]) -> None:
    with pytest.raises(_license.InvalidLicenseError, match="does not verify"):
        _license.verify(
            {"payload": vector["payload"], "signature": vector["signature"]}, VECTORS["public_key"]
        )


def test_another_devices_license_is_named_so_and_the_production_key_holds_no_test_license() -> None:
    with pytest.raises(_license.OtherDeviceError, match="another device's"):
        _license.verify(LICENSE, VECTORS["public_key"], device_key="fedcba9876543210")
    with pytest.raises(_license.InvalidLicenseError, match="does not verify"):
        _license.verify(LICENSE)


def test_it_is_rfc_8032s_ed25519_and_refuses_what_ed25519_refuses() -> None:
    rfc = VECTORS["rfc8032_test_1"]
    public, signature = bytes.fromhex(rfc["public_key_hex"]), bytes.fromhex(rfc["signature_hex"])
    assert _license.ed25519_verify(public, bytes.fromhex(rfc["message_hex"]), signature)
    assert not _license.ed25519_verify(public, b"another message", signature)
    # S at or past the group's order: a signature made malleable is refused
    order = 2**252 + 27742317777372353535851937790883648493
    s = int.from_bytes(signature[32:], "little")
    assert not _license.ed25519_verify(
        public, b"", signature[:32] + (s + order).to_bytes(32, "little")
    )
    assert not _license.ed25519_verify(public[:31], b"", signature), "a key of the wrong size"
    assert not _license.ed25519_verify(public, b"", signature[:63]), "a signature of the wrong size"
    assert not _license.ed25519_verify(b"\xff" * 32, b"", signature), "a key that is no point"


@pytest.mark.parametrize(
    "change",
    [
        {"v": True},
        {"v": 2},
        {"platform": "apple"},
        {"device_key": "0123456789ABCDEF"},
        {"extra": "x"},
        {"org": "not-a-uuid"},
        {"issued_at": "2026-12-05"},
    ],
)
def test_a_payload_of_the_wrong_shape_is_refused_in_words(change: dict[str, Any]) -> None:
    with pytest.raises(_license.InvalidLicenseError):
        _license.check_payload({**LICENSE["payload"], **change})


# ------------------------------------------------------------------------------------------------- the check


def test_each_state_in_its_one_order_and_its_words(home: LocalHome, device: str) -> None:
    missing = check(home)
    assert missing.state == "missing" and missing.words == ENROLL
    folder = enrolled(home)
    held = check(home)
    assert held.active and held.words is None and held.device and held.device["token"]
    assert check(home, key="fedcba9876543210").state == "other_device"
    assert check(home, key="fedcba9876543210").words == (
        "The license here is another device's: it names another device's hardware. " + ENROLL
    )
    unknown = check(home, key=None)
    assert unknown.state == "invalid" and unknown.why == "this device's own id cannot be read"
    platform = check(home, platform="cuda")
    assert platform.state == "invalid" and "a license for silicon, and this device is cuda" in (
        platform.why or ""
    )
    _device.write_status(folder, "revoked", "status")
    revoked = check(home)
    assert revoked.state == "revoked" and revoked.words == (
        "This device's license is revoked: the device was removed from its organization, or its subscription "
        "ended. " + ENROLL
    )
    forged = dict(LICENSE, signature=VECTORS["licenses"][1]["signature"])
    enrolled(home, license_=forged)
    assert check(home).state == "invalid" and "does not verify" in (check(home).why or "")
    (folder / "device.json").write_text("{not json")
    assert check(home).state == "invalid"


def test_the_folder_and_its_files_are_this_users_alone(home: LocalHome, device: str) -> None:
    folder = enrolled(home)
    assert stat.S_IMODE((folder).stat().st_mode) == 0o700
    status = _device.write_status(folder, "active", "status")
    assert status["license_status"] == "active" and status["by"] == "status"
    assert stat.S_IMODE((folder / "status.json").stat().st_mode) == 0o600
    with pytest.raises(ValueError):
        _device.write_status(folder, "paused", "status")


def test_a_devices_key_is_the_salted_hash_of_the_operating_systems_own_id(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # LOCKSTEP the engines: SHA-256 over the salt then the id, its first 16 hex
    assert _device.key_of("0123456789abcdef0123456789abcdef") == "38f40212798eb1d6"
    assert _device.key_of("12345678-ABCD-EF01-2345-6789ABCDEF01") == "fd39d4e0260331c5"
    os_id = tmp_path / "id"
    monkeypatch.setattr(_device, "OS_ID_FILE", os_id)
    monkeypatch.setattr(_device._platform, "system", lambda: "Linux")
    assert _device.device_key() is None, "none: never a host's name"
    os_id.write_text("0123456789abcdef0123456789abcdef\n")
    assert _device.device_key() == "38f40212798eb1d6"
    os_id.write_text("uninitialized\n")
    assert _device.device_key() is None


# ------------------------------------------------------------------------------------------------- the platform


DEVICES = f"{BASE}/api/v1/developer/local/devices"
#: What the platform answers a new device that costs money until its charge is accepted (core's ``charge_refusal``,
#: through its error envelope).
PRICE = {
    "unit_amount_cents": 999,
    "currency": "usd",
    "interval": "month",
    "per": "device",
    "free": 10,
}
CHARGE_SAYS = (
    "Your first 10 devices are enrolled. This one costs $9.99 a month: send `accept_charge`: true to "
    "enroll it."
)
CHARGE = {
    "error": {
        "code": "device_charge_not_accepted",
        "message": CHARGE_SAYS,
        "details": {"price": PRICE},
    },
    "detail": {"error": "device_charge_not_accepted", "message": CHARGE_SAYS, "price": PRICE},
}


def answer(
    name: str = "studio", license_status: str = "active", billing: str = "free"
) -> dict[str, Any]:
    return {
        "data": {
            "device": {"id": DEVICE_ID, "name": name, "license_status": license_status},
            "token": "pk_device_" + "x" * 43,
            "license": LICENSE,
            "billing": billing,
        }
    }


def costs_money(httpx_mock: HTTPXMock) -> None:
    """The platform of an organization whose free devices are enrolled and whose plan bills the next one: refused with
    its price until the request accepts it."""

    def respond(request: httpx.Request) -> httpx.Response:
        if json.loads(request.content).get("accept_charge") is True:
            return httpx.Response(201, json=answer(billing="monthly"))
        return httpx.Response(402, json=CHARGE)

    httpx_mock.add_callback(respond, method="POST", url=DEVICES, is_reusable=True)


def accepted(httpx_mock: HTTPXMock) -> list[Any]:
    """What each enrollment sent said of its charge, in order (None: nothing)."""
    return [
        json.loads(r.content).get("accept_charge")
        for r in httpx_mock.get_requests()
        if r.method == "POST"
    ]


@pytest.fixture
def client() -> Client:
    return Client(api_key="pk_live_test", base_url=BASE, max_retries=0)


def test_enroll_keeps_the_token_and_license_and_says_the_license_holds(
    home: LocalHome, device: str, client: Client, httpx_mock: HTTPXMock
) -> None:
    httpx_mock.add_response(
        method="POST", url=f"{BASE}/api/v1/developer/local/devices", json=answer(), status_code=201
    )
    done = _device.enroll(client, home, name="studio")
    sent = json.loads(httpx_mock.get_requests()[0].content)
    assert (
        sent["name"] == "studio" and sent["platform"] == "silicon" and sent["device_key"] == OWN_KEY
    )
    assert set(sent) == {"name", "platform", "device_key", "engine_version", "sdk_version"}
    assert sent["engine_version"] == "0.1.4" and sent["sdk_version"]
    kept = json.loads((home.device_dir / "device.json").read_text())
    assert kept["token"] == "pk_device_" + "x" * 43 and kept["license"] == LICENSE
    assert kept["api"] == BASE and kept["id"] == DEVICE_ID and kept["schema"] == 1
    assert stat.S_IMODE((home.device_dir / "device.json").stat().st_mode) == 0o600
    status = json.loads((home.device_dir / "status.json").read_text())
    assert status["license_status"] == "active" and status["by"] == "enroll"
    assert done["state"] == "active" and done["again"] is False and done["billing"] == "free"
    assert "pk_device_" not in json.dumps(done) and "token" not in done["device"], (
        "never the token in what is said"
    )
    httpx_mock.add_response(
        method="POST", url=f"{BASE}/api/v1/developer/local/devices", json=answer(), status_code=200
    )
    assert _device.enroll(client, home)["again"] is True


def test_the_eleventh_device_is_checkout_in_words_and_nothing_is_kept(
    home: LocalHome, device: str, client: Client, httpx_mock: HTTPXMock
) -> None:
    httpx_mock.add_response(
        method="POST",
        url=f"{BASE}/api/v1/developer/local/devices",
        status_code=402,
        json={
            "error": {
                "code": "device_license_required",
                "message": "A device past the first 10 is $9.99 a month.",
                "details": {"checkout_url": "https://checkout.stripe.com/c/pay/cs_test_1"},
            },
            "detail": {"error": "device_license_required"},
        },
    )
    with pytest.raises(PaymentRequiredError) as caught:
        _device.enroll(client, home)
    assert caught.value.message == (
        "First 10 devices free, $9.99 a month for each additional device. Finish checkout to add this one: "
        "https://checkout.stripe.com/c/pay/cs_test_1"
    )
    # Checkout showed the price and took the card: the command that follows it is not asked again
    assert caught.value.fix == "Then run `pictograph local device enroll --yes`."
    assert not (home.device_dir / "device.json").exists()


def test_a_device_that_costs_money_is_refused_with_its_price_until_the_charge_is_accepted(
    home: LocalHome, device: str, client: Client, httpx_mock: HTTPXMock
) -> None:
    """An organization that already pays was billed for its 11th device with nothing said. Not accepted, it is refused
    with the price and nothing is kept; accepted, it is sent with the yes."""
    costs_money(httpx_mock)
    with pytest.raises(PaymentRequiredError) as caught:
        _device.enroll(client, home)
    assert caught.value.code == "device_charge_not_accepted" and caught.value.status_code == 402
    assert caught.value.message == (
        "Your first 10 devices are enrolled. This one costs $9.99 a month."
    )
    assert not (home.device_dir / "device.json").exists()
    done = _device.enroll(client, home, accept_charge=True)
    assert done["enrolled"] is True and done["billing"] == "monthly"
    assert accepted(httpx_mock) == [None, True], "never sent unless it was said"


def test_every_price_said_is_made_of_one_pair_of_constants() -> None:
    """The two constants of ``_device``, which the platform's own tests hold to what it bills."""
    from pictograph.cli.commands import local as cli

    said = f"first {_device.FREE_DEVICES} devices free, {_device.MONTHLY_PRICE} for each additional device"
    assert said == _device.PRICE_WORDS
    group = next(g for g in cli.app.registered_groups if g.name == "device")
    enroll = next(c for c in cli.device_app.registered_commands if c.name == "enroll")
    for help_ in (group.help, enroll.help):
        assert said in str(help_), "the CLI's help states another price"
    for words in (_device.CHARGE_WORDS, _device.BILLING_WORDS["monthly"]):
        assert _device.MONTHLY_PRICE in words
    for words in (_device.CHARGE_WORDS, _device.BILLING_WORDS["free"]):
        assert f"first {_device.FREE_DEVICES} devices" in words


@pytest.mark.parametrize("status_code", [401, 403])
def test_a_key_that_may_not_enroll_is_said_so(
    home: LocalHome, device: str, client: Client, httpx_mock: HTTPXMock, status_code: int
) -> None:
    httpx_mock.add_response(
        method="POST",
        url=f"{BASE}/api/v1/developer/local/devices",
        status_code=status_code,
        json={"detail": "Insufficient role"},
    )
    with pytest.raises(LocalConflictError, match="needs an admin's API key"):
        _device.enroll(client, home)
    assert not home.device_dir.exists()


def test_offline_nothing_is_asked_of_the_platform(
    home: LocalHome, device: str, client: Client, httpx_mock: HTTPXMock
) -> None:
    """Rule 15: offline, enroll and remove are refused before a request exists, and status checks this device alone
    (an empty ``httpx_mock``: any request would fail this test)."""
    enrolled(home)
    home.set_mode("offline")
    with pytest.raises(LocalConflictError, match="offline"):
        _device.enroll(client, home)
    with pytest.raises(LocalConflictError, match="offline"):
        _device.remove(client, home)
    found = _device.status(home, client=client)
    assert found["state"] == "active" and found["refreshed"] is False
    assert found["refresh_error"] == "offline: checked on this device alone"
    assert httpx_mock.get_requests() == []


def test_status_asks_the_platform_and_writes_what_it_says(
    home: LocalHome, device: str, client: Client, httpx_mock: HTTPXMock
) -> None:
    enrolled(home)
    httpx_mock.add_response(
        method="GET",
        url=f"{BASE}/api/v1/developer/local/devices/{DEVICE_ID}",
        json={
            "data": {
                "id": DEVICE_ID,
                "name": "studio",
                "status": "removed",
                "state": None,
                "license_status": "revoked",
                "last_seen_at": "2026-12-05T12:01:00Z",
            }
        },
    )
    found = _device.status(home, client=client)
    assert found["state"] == "revoked" and found["refreshed"] is True
    assert found["platform"]["last_seen_at"] == "2026-12-05T12:01:00Z"
    said = json.loads((home.device_dir / "status.json").read_text())
    assert said["license_status"] == "revoked" and said["by"] == "status"
    assert "pk_device_" not in json.dumps(found) and "token" not in found["device"]


def test_a_status_the_platform_cannot_answer_leaves_the_check_made_here(
    home: LocalHome, device: str, client: Client, httpx_mock: HTTPXMock
) -> None:
    enrolled(home)
    httpx_mock.add_response(
        method="GET",
        url=f"{BASE}/api/v1/developer/local/devices/{DEVICE_ID}",
        status_code=404,
        json={"detail": "Not Found"},
    )
    found = _device.status(home, client=client)
    assert found["state"] == "active" and found["refreshed"] is False
    assert "no device" in found["refresh_error"]
    assert json.loads((home.device_dir / "status.json").read_text())["by"] == "enroll", "unchanged"


def test_remove_ends_the_license_then_its_folder(
    home: LocalHome, device: str, client: Client, httpx_mock: HTTPXMock
) -> None:
    enrolled(home)
    httpx_mock.add_response(
        method="DELETE",
        url=f"{BASE}/api/v1/developer/local/devices/{DEVICE_ID}",
        json={"data": {"id": DEVICE_ID, "status": "removed"}},
    )
    done = _device.remove(client, home)
    assert done["removed"] is True and not home.device_dir.exists()
    with pytest.raises(LocalNotFoundError, match="not enrolled"):
        _device.remove(client, home)


def test_a_removal_the_platform_refuses_removes_nothing_here(
    home: LocalHome, device: str, client: Client, httpx_mock: HTTPXMock
) -> None:
    enrolled(home)
    httpx_mock.add_response(
        method="DELETE",
        url=f"{BASE}/api/v1/developer/local/devices/{DEVICE_ID}",
        status_code=404,
        json={"detail": "Not Found"},
    )
    with pytest.raises(LocalNotFoundError, match="nothing was removed"):
        _device.remove(client, home)
    assert (home.device_dir / "device.json").exists()


# ------------------------------------------------------------------------------------------------- the CLI


@pytest.fixture
def runner(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> CliRunner:
    fake_home = tmp_path / "user"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setattr("pictograph.cli._config.CONFIG_DIR", fake_home / ".pictograph")
    monkeypatch.setattr(
        "pictograph.cli._config.CONFIG_PATH", fake_home / ".pictograph" / "config.toml"
    )
    monkeypatch.setenv("PICTOGRAPH_API_KEY", "pk_live_test")
    monkeypatch.setenv("PICTOGRAPH_BASE_URL", BASE)
    monkeypatch.setenv("PICTOGRAPH_MAX_RETRIES", "0")
    monkeypatch.setenv("COLUMNS", "200")
    return CliRunner()


@pytest.fixture
def terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    """The command run in a terminal: the runner's stdin says it is one, its answers still the test's."""
    import click.testing
    import typer.testing

    for module in (typer.testing, click.testing):  # the runner's own stream class, whichever has it
        stream = getattr(module, "_NamedTextIOWrapper", None)
        if stream is not None:
            monkeypatch.setattr(
                stream, "isatty", lambda self: self.name == "<stdin>", raising=False
            )


QUESTION = (
    "Your first 10 devices are enrolled. This one costs $9.99 a month. Enroll this device? [y/N]"
)


def test_in_a_terminal_a_device_that_costs_money_is_asked_about_and_no_is_the_default(
    runner: CliRunner, terminal: None, home: LocalHome, device: str, httpx_mock: HTTPXMock
) -> None:
    costs_money(httpx_mock)
    for said in ("n\n", "\n"):
        declined = runner.invoke(app, ["local", "device", "enroll"], input=said)
        assert declined.exit_code == ExitCode.FAILED, declined.output
        assert QUESTION in declined.output and "Enrolled this device" not in declined.output
    assert accepted(httpx_mock) == [None, None], "a no sends nothing more"
    assert not (home.device_dir / "device.json").exists()
    agreed = runner.invoke(app, ["local", "device", "enroll"], input="y\n")
    assert agreed.exit_code == 0, agreed.output
    assert accepted(httpx_mock)[2:] == [None, True]
    lines = agreed.stdout.splitlines()
    assert "$9.99 a month." in lines, "what it costs, said after its enrollment too"
    assert (home.device_dir / "device.json").exists()


@pytest.mark.parametrize("where", ["a pipe", "a pipe, --json", "a terminal, --json"])
def test_with_nobody_to_ask_a_device_that_costs_money_is_refused_with_its_price_and_yes(
    runner: CliRunner,
    request: pytest.FixtureRequest,
    home: LocalHome,
    device: str,
    httpx_mock: HTTPXMock,
    where: str,
) -> None:
    """A script or an agent is never enrolled into a charge, and is told what would accept it. An answer piped in is
    not one: nothing is asked."""
    if where.startswith("a terminal"):
        request.getfixturevalue("terminal")
    costs_money(httpx_mock)
    command = ["local", "device", "enroll", *(["--json"] if "--json" in where else [])]
    refused = runner.invoke(app, command, input="y\n")
    assert refused.exit_code == ExitCode.PAYMENT, refused.output
    assert "Enroll this device?" not in refused.output and accepted(httpx_mock) == [None]
    assert not (home.device_dir / "device.json").exists()
    if "--json" in where:
        error = json.loads(refused.stderr.splitlines()[-1])["error"]
        assert error["code"] == "device_charge_not_accepted" and error["details"] == {
            "price": PRICE
        }
        assert "$9.99 a month" in error["message"] and "--yes" in error["fix"]
    else:
        assert "This one costs $9.99 a month." in refused.output and "--yes" in refused.output


@pytest.mark.parametrize(
    ("billing", "says"),
    [
        ("monthly", "$9.99 a month."),
        ("free", "Free: one of your first 10 devices."),
        ("contract", "Billed by your organization's contract."),
    ],
)
def test_yes_accepts_the_charge_at_once_and_the_enrollment_says_what_the_device_costs(
    runner: CliRunner,
    home: LocalHome,
    device: str,
    httpx_mock: HTTPXMock,
    billing: str,
    says: str,
) -> None:
    """``--yes`` is sent with the first request, whatever the device turns out to cost, and what it costs is said."""
    httpx_mock.add_response(
        method="POST", url=DEVICES, json=answer(billing=billing), status_code=201, is_reusable=True
    )
    done = runner.invoke(app, ["local", "device", "enroll", "--yes"])
    assert done.exit_code == 0, done.output
    assert says in done.stdout.splitlines() and accepted(httpx_mock) == [True]
    again = runner.invoke(app, ["local", "device", "enroll", "--yes", "--json"])
    assert again.exit_code == 0 and json.loads(again.stdout)["billing"] == billing


def test_the_cli_enrolls_says_the_status_and_removes(
    runner: CliRunner, home: LocalHome, device: str, httpx_mock: HTTPXMock
) -> None:
    httpx_mock.add_response(
        method="POST", url=f"{BASE}/api/v1/developer/local/devices", json=answer(), status_code=201
    )
    done = runner.invoke(app, ["local", "device", "enroll", "--name", "studio"])
    assert done.exit_code == 0, done.output
    assert 'Enrolled this device as "studio"' in done.stdout and "The license holds" in done.stdout
    assert "pk_device_" not in done.output, "the token is never printed"
    httpx_mock.add_response(
        method="GET",
        url=f"{BASE}/api/v1/developer/local/devices/{DEVICE_ID}",
        json={
            "data": {
                "id": DEVICE_ID,
                "name": "studio",
                "license_status": "active",
                "state": "online",
            }
        },
    )
    status = runner.invoke(app, ["local", "device", "status", "--json"])
    assert status.exit_code == 0, status.output
    said = json.loads(status.stdout)
    assert (
        said["state"] == "active"
        and said["refreshed"] is True
        and "pk_device_" not in status.stdout
    )
    refused = runner.invoke(app, ["local", "device", "remove", "--json"])
    assert refused.exit_code == ExitCode.INVALID and "add --yes" in refused.output
    httpx_mock.add_response(
        method="DELETE",
        url=f"{BASE}/api/v1/developer/local/devices/{DEVICE_ID}",
        json={"data": {"id": DEVICE_ID, "status": "removed"}},
    )
    removed = runner.invoke(app, ["local", "device", "remove", "--yes"])
    assert removed.exit_code == 0, removed.output
    assert "the license ended" in removed.stdout and not home.device_dir.exists()


def test_the_cli_says_checkout_with_the_payment_exit(
    runner: CliRunner, home: LocalHome, device: str, httpx_mock: HTTPXMock
) -> None:
    httpx_mock.add_response(
        method="POST",
        url=f"{BASE}/api/v1/developer/local/devices",
        status_code=402,
        json={"detail": {"checkout_url": "https://checkout.stripe.com/c/pay/cs_test_2"}},
    )
    done = runner.invoke(app, ["local", "device", "enroll"])
    assert done.exit_code == ExitCode.PAYMENT
    assert "First 10 devices free, $9.99 a month for each additional device." in done.output
    assert "https://checkout.stripe.com/c/pay/cs_test_2" in done.output


def test_status_of_a_device_never_enrolled_says_what_to_do(
    runner: CliRunner, home: LocalHome
) -> None:
    done = runner.invoke(app, ["local", "device", "status"])
    assert done.exit_code == 0, done.output
    assert (
        "This device is not enrolled." in done.stdout
        and "pictograph local device enroll" in done.stdout
    )


# ------------------------------------------------------------------------------------------------- doctor


def test_doctors_device_row(home: LocalHome, device: str) -> None:
    row = _device.doctor_row(home)
    assert row == {"check": "device", "status": "info", "detail": f"Not enrolled. {ENROLL}"}
    enrolled(home)
    row = _device.doctor_row(home)
    assert row["status"] == "ok" and row["detail"].startswith(f'Enrolled as "studio" ({DEVICE_ID})')
    # a service started before the enrollment takes the license at its next start
    services = home.root / "services"
    services.mkdir()
    (services / "deployment-street-1a2b3c4d.json").write_text(
        json.dumps(
            {
                "id": "deployment-street-1a2b3c4d",
                "name": "street",
                "kind": "deployment",
                "started_at": "2026-12-04T09:00:00Z",
            }
        )
    )
    assert "street started before it was enrolled" in _device.doctor_row(home)["detail"]
    assert "`pictograph local restart`" in _device.doctor_row(home)["detail"]
    _device.write_status(home.device_dir, "revoked", "heartbeat")
    revoked = _device.doctor_row(home)
    assert revoked["status"] == "info" and "is revoked" in revoked["detail"]


# ------------------------------------------------------------------------------------------------- every engine


def test_every_engine_is_named_this_devices_folder(home: LocalHome, tmp_path: Path) -> None:
    from pictograph.local._engine import DEVICE_DIR_ENV, engine_command, run_args

    bundle_dir = tmp_path / "b"
    words = run_args(bundle_dir, source="street.mp4", headless=True)
    silicon = engine_command(
        tmp_path / "engine",
        words,
        accelerator="silicon",
        bundle_dir=bundle_dir,
        offline=False,
        device_dir=home.device_dir,
    )
    assert silicon.env[DEVICE_DIR_ENV] == str(home.device_dir) == str(home.root / "device")


# ------------------------------------------------------------------------------------------------- SDK 1.69.246's home


def _old_home(home: LocalHome) -> Path:
    """A deployment kept the 0.1.3 way: its engine `apple` in its own manifest, its version's and the versions' record,
    and its service's record as `start` kept it then."""
    folder = home.kind_dir("deployment") / "street"
    (folder / "versions" / "v1").mkdir(parents=True)
    manifest = {
        "version": 1,
        "kind": "deployment",
        "name": "street",
        "spec": "spec.json",
        "configs": "configs.json",
        "models": [],
        "accelerator": "apple",
        "local_version": "v1",
    }
    for path in (
        folder / "spec.json",
        folder / "configs.json",
        folder / "versions" / "v1" / "spec.json",
        folder / "versions" / "v1" / "configs.json",
    ):
        path.write_text("{}" if path.name == "spec.json" else "[]")
    (folder / "bundle.json").write_text(json.dumps(manifest))
    (folder / "versions" / "v1" / "bundle.json").write_text(
        json.dumps({**manifest, "local_version": None})
    )
    (folder / "versions.json").write_text(
        json.dumps(
            {
                "current": "v1",
                "versions": [
                    {
                        "id": "v1",
                        "folder": "versions/v1",
                        "manifest": {**manifest, "local_version": None},
                    }
                ],
            }
        )
    )
    services = home.root / "services"
    services.mkdir()
    (services / "deployment-street-1a2b3c4d.json").write_text(
        json.dumps(
            {
                "id": "deployment-street-1a2b3c4d",
                "kind": "deployment",
                "name": "street",
                "source": "rtsp://cam/live",
                "manager": "launchd",
                "unit": "~/Library/LaunchAgents/io.pictograph.local.deployment-street-1a2b3c4d.plist",
                "container": None,
                "argv": ["/opt/engine", "run", "--bundle", str(folder), "--headless"],
                "flags": {"confidence": 0.5},
                "at_boot": False,
                "started_at": "2026-12-01T09:00:00Z",
            }
        )
    )
    return folder


def test_a_home_kept_by_sdk_1_69_246_runs_on_as_silicon_once_migrated(home: LocalHome) -> None:
    folder = _old_home(home)
    record = (home.root / "services" / "deployment-street-1a2b3c4d.json").read_text()
    bundle = home.bundle("deployment", "street")
    assert bundle.accelerator == "silicon"
    for path in (folder / "bundle.json", folder / "versions" / "v1" / "bundle.json"):
        assert json.loads(path.read_text())["accelerator"] == "silicon", path
    kept = json.loads((folder / "versions.json").read_text())
    assert kept["versions"][0]["manifest"]["accelerator"] == "silicon"
    assert not home.config_path.exists(), (
        "nothing kept to say so: config.json holds the device's choices alone"
    )
    assert (home.root / "services" / "deployment-street-1a2b3c4d.json").read_text() == record, (
        "a service's record names no engine: kept as it is, and started again as it was"
    )
    assert [b.name for b in LocalHome(home.root).bundles("deployment")] == ["street"]


def test_an_old_export_is_imported_as_silicon(home: LocalHome, tmp_path: Path) -> None:
    from pictograph.local._store import silicon_named

    head = {"kind": "deployment", "accelerator": "apple"}
    assert silicon_named(head) and head["accelerator"] == "silicon"
    cuda = {"accelerator": "cuda"}
    assert not silicon_named(cuda) and cuda["accelerator"] == "cuda"
