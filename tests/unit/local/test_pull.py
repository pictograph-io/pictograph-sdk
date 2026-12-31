"""A bundle from the platform, once: the bundle routes (sync and async, by name), the 409 ``model_preparing`` wait with
its ``Retry-After``, ``model_unavailable`` in the platform's words, and the bundle kept whole - its programs fetched
from their capability URLs, checked and unpacked, a program that did not change kept, its settings kept, a name another
bundle holds refused."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import tarfile
from pathlib import Path
from typing import Any

import pytest
from pytest_httpx import HTTPXMock

from pictograph import Client
from pictograph.aio import AsyncClient
from pictograph.cli._errors import classify
from pictograph.exceptions import ConflictError, PollTimeoutError, from_response
from pictograph.local import LocalConflictError, LocalHome, LocalInputError
from pictograph.local._engine import CUDA_IMAGE_DEFAULT
from pictograph.local._pull import install, pull, request_bundle
from pictograph.models.local import LocalBundle
from pictograph.resources._local import local_body, local_headers, local_path

BASE = "https://api.test.local"
KEY = "pk_live_test"
ARTIFACT_URL = "https://files.test/local/street-ane.tar?Expires=1&Signature=s"


def _tar(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


PROGRAM = _tar(
    {
        "manifest.json": b'{"variant": "ios18-ane"}',
        "model.mlpackage/Manifest.json": b"{}",
        "model.mlpackage/Data/weights.bin": b"w" * 64,
        "reference/frame.png": b"png",
    }
)


def _answer(*, model_id: str = "m-1", **over: Any) -> dict[str, Any]:
    bundle: dict[str, Any] = {
        "version": 1,
        "kind": "deployment",
        "name": "Swift Falcon",
        "accelerator": "silicon",
        "source": {"type": "deployment", "id": "dep-1", "name": "Swift Falcon"},
        "spec": {"version": 1, "name": "swift-falcon"},
        "models": [
            {
                "id": "model",
                "model_id": model_id,
                "name": "Street detector",
                "model_type": "object_detection",
                "architecture": "RF-DETR Nano",
                "version_id": "v-3",
                "version": 3,
                "precision": "fp16",
                "config": {"_pictograph": {"class_names": ["car"]}},
                "artifact": {
                    "url": ARTIFACT_URL,
                    "bytes": len(PROGRAM),
                    "sha256": hashlib.sha256(PROGRAM).hexdigest(),
                    "variant": "ios18-ane",
                    "toolchain": "coremltools 9.0",
                    "cache_key": "v-3:fp16:ane",
                    "compute_units": "cpuAndNeuralEngine",
                    "filename": "coreml-ios18-ane.tar",
                    "layout": 1,  # the platform's PACKAGE_LAYOUT, a number (a string here hid a live failure)
                    "recipe": "ane",
                    "runtime": "coreml",
                    "format": "mlpackage",
                    "target": "iphone",
                    "precision": "fp16",
                },
            }
        ],
        "visualization": {"class_seed": ["car"], "class_colors": {"car": "#ed3e49"}, "draw": {}},
        "inference_config": {"confidence": 0.5},
        "made_at": "2026-11-29T10:00:00Z",
        "urls_expire_at": "2026-11-29T11:00:00Z",
        "brand_new_key": "ignored",
    }
    bundle.update(over)
    return {"bundle": bundle}


def _bundle(**over: Any) -> LocalBundle:
    return LocalBundle.model_validate(_answer(**over)["bundle"])


@pytest.fixture
def client() -> Client:
    c = Client(api_key=KEY, base_url=BASE, max_retries=0)
    yield c
    c.close()


# ------------------------------------------------------------------------------------------------------- the routes


def test_the_bundle_routes_send_the_name_and_what_was_asked(
    client: Client, httpx_mock: HTTPXMock
) -> None:
    httpx_mock.add_response(
        method="POST",
        url=f"{BASE}/api/v1/developer/deployments/Swift%20Falcon/local",
        json=_answer(),
    )
    httpx_mock.add_response(
        method="POST", url=f"{BASE}/api/v1/developer/models/street%2Fdetector/local", json=_answer()
    )
    httpx_mock.add_response(
        method="POST",
        url=f"{BASE}/api/v1/developer/workflows/gate/local",
        json=_answer(kind="workflow", name="gate"),
    )
    found = client.deployments.local_bundle("Swift Falcon")
    assert (
        found.models[0].artifact is not None
        and found.models[0].artifact.cache_key == "v-3:fp16:ane"
    )
    client.models.local_bundle(
        "street/detector",
        name=" Street local ",
        inference_config={"confidence": 0.4},
        precision="fp32",
    )
    assert client.workflows.local_bundle("gate", accelerator="cuda").kind == "workflow"
    bodies = [json.loads(r.content) for r in httpx_mock.get_requests()]
    assert bodies == [
        {"accelerator": "silicon"},
        {
            "accelerator": "silicon",
            "precision": "fp32",
            "name": "Street local",
            "inference_config": {"confidence": 0.4},
        },
        {"accelerator": "cuda"},
    ]


def test_the_async_twins_send_the_same(httpx_mock: HTTPXMock) -> None:
    for route in ("deployments/street", "models/street", "workflows/gate"):
        httpx_mock.add_response(
            method="POST",
            url=f"{BASE}/api/v1/developer/{route}/local",
            json=_answer(kind="workflow" if "workflows" in route else "deployment"),
        )

    async def go() -> list[str]:
        async with AsyncClient(api_key=KEY, base_url=BASE, max_retries=0) as aio:
            got = [
                await aio.deployments.local_bundle("street", precision="fp16"),
                await aio.models.local_bundle("street", name="street-local"),
                await aio.workflows.local_bundle("gate"),
            ]
        return [g.kind for g in got]

    assert asyncio.run(go()) == ["deployment", "deployment", "workflow"]
    bodies = [json.loads(r.content) for r in httpx_mock.get_requests()]
    assert bodies == [
        {"accelerator": "silicon", "precision": "fp16"},
        {"accelerator": "silicon", "name": "street-local"},
        {"accelerator": "silicon"},
    ]


def test_a_bundle_is_asked_for_with_the_engine_this_device_has(
    httpx_mock: HTTPXMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The platform hands out what that engine reads (a KESTRL's FP16 graph, from the CUDA engine's 0.1.9 on; a workflow
    written with the newer blocks). In a header: the body is what a platform from before it takes."""
    monkeypatch.delenv("PICTOGRAPH_LOCAL_CUDA_IMAGE", raising=False)
    monkeypatch.setattr("pictograph.local._engine.find_engine", lambda: "engine")
    monkeypatch.setattr("pictograph.local._engine.version", lambda _engine: {"version": "0.1.12"})
    httpx_mock.add_response(method="POST", json=_answer(), is_reusable=True)
    kinds = ("deployments", "models", "workflows")

    async def twins() -> None:
        async with AsyncClient(api_key=KEY, base_url=BASE, max_retries=0) as aio:
            for kind in kinds:
                for accelerator in ("cuda", "silicon"):
                    await getattr(aio, kind).local_bundle("street", accelerator=accelerator)

    with Client(api_key=KEY, base_url=BASE, max_retries=0) as client:
        for kind in kinds:
            for accelerator in ("cuda", "silicon"):
                getattr(client, kind).local_bundle("street", accelerator=accelerator)
    asyncio.run(twins())
    pinned = CUDA_IMAGE_DEFAULT.split("@")[0].rsplit(":", 1)[1]
    asked = [
        (json.loads(r.content), r.headers.get("X-Pictograph-Local-Engine"))
        for r in httpx_mock.get_requests()
    ]
    assert asked == [({"accelerator": "cuda"}, pinned), ({"accelerator": "silicon"}, "0.1.12")] * 6
    assert tuple(int(n) for n in pinned.split(".")) >= (0, 1, 9), "the first that reads that graph"
    monkeypatch.setenv("PICTOGRAPH_LOCAL_CUDA_IMAGE", "an-image-of-ones-own")
    assert local_headers("cuda") is None, "an engine that says no version is told of none"
    monkeypatch.setattr("pictograph.local._engine.find_engine", _nowhere)
    assert local_headers("silicon") is None, "a Mac without its engine asks as it did"


def _nowhere() -> Any:
    raise FileNotFoundError("no engine on this device")


def test_what_a_route_cannot_take_is_refused_before_any_request() -> None:
    for kwargs, words in [
        ({"accelerator": "tpu", "precision": None}, "accelerator"),
        ({"accelerator": "silicon", "precision": "int8"}, "precision"),
        ({"accelerator": "silicon", "precision": None, "name": "  "}, "name is 1 to 100"),
        ({"accelerator": "silicon", "precision": None, "name": "x" * 101}, "name is 1 to 100"),
        (
            {"accelerator": "silicon", "precision": None, "inference_config": [1]},
            "inference_config",
        ),
    ]:
        with pytest.raises(ValueError, match=words):
            local_body(**kwargs)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Name the"):
        local_path("/x/", "  ")


def test_a_409_says_when_to_ask_again() -> None:
    error = from_response(
        409,
        body={"error": {"code": "model_preparing", "message": "Building its program."}},
        headers={"Retry-After": "20"},
    )
    assert (
        isinstance(error, ConflictError)
        and error.code == "model_preparing"
        and error.retry_after == 20
    )
    assert classify(error).retry_after == 20  # the CLI's JSON error says it too
    assert from_response(409, body={"detail": "taken"}).retry_after is None


# ------------------------------------------------------------------------------------------------------- the wait


def _preparing(retry_after: float | None) -> ConflictError:
    return ConflictError(
        "Its program is being built.",
        status_code=409,
        code="model_preparing",
        retry_after=retry_after,
    )


def test_a_pull_waits_while_the_program_is_built() -> None:
    answers: list[Any] = [_preparing(20), _preparing(None), _preparing(500), _bundle()]
    waits: list[tuple[float, float, str]] = []
    now = [0.0]

    def fetch() -> LocalBundle:
        found = answers.pop(0)
        if isinstance(found, Exception):
            raise found
        return found

    def sleep(seconds: float) -> None:
        now[0] += seconds

    got = request_bundle(
        fetch, on_wait=lambda d, w, m: waits.append((d, w, m)), sleep=sleep, clock=lambda: now[0]
    )
    assert got.name == "Swift Falcon"
    assert [d for d, _w, _m in waits] == [
        20,
        15,
        120,
    ]  # its Retry-After; none: 15 s; never more than 120 s
    assert waits[1][1] == 20 and waits[0][2] == "Its program is being built."


def test_a_pull_stops_waiting_at_its_timeout() -> None:
    now = [0.0]

    def fetch() -> LocalBundle:
        raise _preparing(60)

    def sleep(seconds: float) -> None:
        now[0] += seconds

    with pytest.raises(PollTimeoutError, match="still being built"):
        request_bundle(fetch, timeout=100, sleep=sleep, clock=lambda: now[0])
    assert now[0] == 60


def test_a_model_that_cannot_be_built_is_said_in_the_platforms_words() -> None:
    def fetch() -> LocalBundle:
        raise ConflictError(
            "This model's architecture has no Core ML program.",
            status_code=409,
            code="model_unavailable",
        )

    with pytest.raises(ConflictError, match="no Core ML program") as caught:
        request_bundle(fetch, sleep=lambda _s: pytest.fail("never waits"))
    assert caught.value.code == "model_unavailable"


# ------------------------------------------------------------------------------------------------------- keeping it


class _Downloads:
    """The transport's ranged download, played: each URL's bytes written and checked as it would."""

    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = files
        self.asked: list[str] = []

    def __call__(
        self,
        url: str,
        path: Path,
        *,
        expected_size: int | None = None,
        check: Any = None,
        progress: Any = None,
    ) -> Path:
        self.asked.append(url)
        data = self.files[url]
        assert expected_size in (None, len(data))
        path.write_bytes(data)
        if progress is not None:
            progress(len(data), len(data))
        if check is not None:
            check(path)
        return path


def _version_dir(bundle: Any) -> Path:
    """The folder of the version a bundle runs (its own manifest names it)."""
    assert bundle.local_version, "a pulled bundle runs a version"
    return Path(bundle.dir) / "versions" / bundle.local_version


def _listed(folder: Path) -> list[str]:
    """What a kind's folder lists as bundles (a bundle's lock beside it, `.<name>.lock`, is no bundle)."""
    return sorted(p.name for p in folder.iterdir() if not p.name.startswith("."))


def test_a_bundle_is_kept_whole(home: LocalHome) -> None:
    downloads = _Downloads({ARTIFACT_URL: PROGRAM})
    progress: list[tuple[str, int, int]] = []
    bundle = install(
        home,
        _bundle(),
        kind="deployment",
        download=downloads,
        platform=BASE,
        precision=None,
        progress=lambda w, d, t: progress.append((w, d, t)),
    )
    assert (
        bundle.name == "Swift Falcon" and bundle.dir == home.kind_dir("deployment") / "Swift Falcon"
    )
    version = _version_dir(bundle)
    own = json.loads((version / "bundle.json").read_text())
    assert own["models"][0]["coreml"] == "models/Street detector/model.mlpackage", (
        "a version is a bundle on its own: its paths its own folder's"
    )
    manifest = json.loads((bundle.dir / "bundle.json").read_text())
    assert manifest["local_version"] == version.name
    assert (
        manifest["models"][0]["coreml"]
        == f"versions/{version.name}/models/Street detector/model.mlpackage"
    ), "the bundle's own manifest names the files of the version it runs"
    assert (manifest["spec"], manifest["configs"], manifest["visualization"]) == (
        f"versions/{version.name}/spec.json",
        f"versions/{version.name}/configs.json",
        f"versions/{version.name}/visualization.json",
    )
    assert manifest["settings"] == "settings.json", "its settings are every version's"
    assert manifest["models"][0]["compute_units"] == "cpuAndNeuralEngine"
    kept = manifest["models"][0]
    assert (kept["runtime"], kept["format"], kept["target"], kept["recipe"], kept["layout"]) == (
        "coreml",
        "mlpackage",
        "iphone",
        "ane",
        1,
    )
    assert kept["filename"] == "coreml-ios18-ane.tar" and kept["variant"] == "ios18-ane"
    assert manifest["mark"] is None
    assert manifest["source"] == {"type": "deployment", "id": "dep-1", "name": "Swift Falcon"}
    assert (
        manifest["platform"] == BASE
        and manifest["precision"] == "fp16"
        and manifest["pulled_at"].endswith("Z")
    )
    assert bundle.spec() == {"version": 1, "name": "swift-falcon"}
    assert json.loads((version / "spec.json").read_text()) == {
        "version": 1,
        "name": "swift-falcon",
    }
    assert bundle.configs() == [{"_pictograph": {"class_names": ["car"]}}]
    assert bundle.visualization() == {
        "class_seed": ["car"],
        "class_colors": {"car": "#ed3e49"},
        "draw": {},
    }
    assert (
        version / "models" / "Street detector" / "model.mlpackage" / "Data" / "weights.bin"
    ).is_file()
    assert (version / "models" / "Street detector" / "reference" / "frame.png").is_file()
    assert not list((version / "models").glob(".*.tar"))
    assert not (version / "settings.json").exists() and (bundle.dir / "settings.json").is_file()
    assert bundle.settings()["confidence"] is None and bundle.inference_config == {
        "confidence": 0.5
    }
    assert progress == [("Street detector", len(PROGRAM), len(PROGRAM))]
    assert _listed(home.kind_dir("deployment")) == ["Swift Falcon"]
    assert sorted(p.name for p in bundle.dir.iterdir()) == [
        "bundle.json",
        "settings.json",
        "versions",
        "versions.json",
    ]


def test_a_workflows_watermark_is_kept_beside_it_to_draw_offline(home: LocalHome) -> None:
    png = b"\x89PNG\r\n\x1a\nmark"
    answer = _bundle(
        kind="workflow",
        name="gate",
        mark={"data": base64.b64encode(png).decode(), "content_type": "image/png"},
    )
    bundle = install(home, answer, kind="workflow", download=_Downloads({ARTIFACT_URL: PROGRAM}))
    assert (_version_dir(bundle) / "mark.png").read_bytes() == png
    assert bundle.manifest["mark"] == {
        "file": f"versions/{bundle.local_version}/mark.png",
        "content_type": "image/png",
        "bytes": len(png),
    }
    jpeg = _bundle(
        kind="workflow",
        name="gate",
        mark={"data": base64.b64encode(b"j").decode(), "content_type": "image/jpeg"},
    )
    assert (
        install(home, jpeg, kind="workflow", download=_Downloads({ARTIFACT_URL: PROGRAM}))
        .manifest["mark"]["file"]
        .endswith("/mark.jpg")
    )
    broken = _bundle(
        kind="workflow", name="gate", mark={"data": "not base64!!", "content_type": "image/png"}
    )
    assert (
        install(
            home, broken, kind="workflow", download=_Downloads({ARTIFACT_URL: PROGRAM})
        ).manifest["mark"]
        is None
    )


def test_pulling_again_keeps_its_settings_and_a_program_that_did_not_change(
    home: LocalHome,
) -> None:
    downloads = _Downloads({ARTIFACT_URL: PROGRAM})
    first = install(home, _bundle(), kind="deployment", download=downloads)
    first.update_settings({"confidence": 0.7})
    compiled = _version_dir(first) / "models" / "Street detector" / "model.mlmodelc"
    compiled.mkdir()
    (compiled / "coremldata.bin").write_bytes(b"compiled once")
    again = install(home, _bundle(), kind="deployment", download=downloads)
    assert downloads.asked == [ARTIFACT_URL]  # not fetched a second time
    assert again.settings()["confidence"] == 0.7
    assert again.local_version != first.local_version, "a new version beside the one before"
    assert (
        _version_dir(again) / "models" / "Street detector" / "model.mlmodelc" / "coremldata.bin"
    ).read_bytes() == (b"compiled once")
    assert (compiled / "coremldata.bin").read_bytes() == b"compiled once", (
        "the version before is kept as it was: a running run's files are never touched"
    )
    assert _listed(home.kind_dir("deployment")) == ["Swift Falcon"]


def test_a_name_another_bundle_holds_is_refused(home: LocalHome) -> None:
    downloads = _Downloads({ARTIFACT_URL: PROGRAM})
    install(home, _bundle(), kind="deployment", download=downloads, name="street")
    other = _bundle(source={"type": "model", "id": "m-9", "name": "Other"})
    with pytest.raises(LocalConflictError, match="is here already") as caught:
        install(home, other, kind="deployment", download=downloads, name="street")
    assert "--name" in (caught.value.fix or "")
    assert (
        install(home, other, kind="deployment", download=downloads, name="street-2").name
        == "street-2"
    )


@pytest.mark.parametrize(
    ("over", "words"),
    [
        ({"version": 2}, "newer than this pictograph"),
        ({"kind": "workflow"}, "workflow's bundle for a deployment"),
        ({"accelerator": "tpu"}, "does not know"),
    ],
)
def test_a_bundle_this_pictograph_cannot_keep_is_refused(
    home: LocalHome, over: dict, words: str
) -> None:
    with pytest.raises(LocalInputError, match=words):
        install(home, _bundle(**over), kind="deployment", download=_Downloads({}))
    assert not home.kind_dir("deployment").exists() or not list(
        home.kind_dir("deployment").iterdir()
    )


def test_a_program_that_is_missing_wrong_or_cpu_only_leaves_nothing_behind(home: LocalHome) -> None:
    model = _answer()["bundle"]["models"][0]
    cases = [
        ({**model, "artifact": None}, "no Core ML program"),
        (
            {**model, "artifact": {**model["artifact"], "compute_units": "cpuOnly"}},
            "never the CPU alone",
        ),
        ({**model, "artifact": {**model["artifact"], "sha256": "0" * 64}}, "did not arrive whole"),
    ]
    for broken, words in cases:
        with pytest.raises(LocalInputError, match=words):
            install(
                home,
                _bundle(models=[broken]),
                kind="deployment",
                download=_Downloads({ARTIFACT_URL: PROGRAM}),
            )
    empty = _tar({"manifest.json": b"{}"})
    hollow = {
        **model,
        "artifact": {
            **model["artifact"],
            "bytes": len(empty),
            "sha256": hashlib.sha256(empty).hexdigest(),
        },
    }
    with pytest.raises(LocalInputError, match=r"holds no model\.mlpackage"):
        install(
            home,
            _bundle(models=[hollow]),
            kind="deployment",
            download=_Downloads({ARTIFACT_URL: empty}),
        )
    assert list(home.kind_dir("deployment").iterdir()) == []


def test_two_models_of_one_name_get_folders_of_their_own_and_fp32_runs_on_the_gpu(
    home: LocalHome,
) -> None:
    model = _answer()["bundle"]["models"][0]
    art = {k: v for k, v in model["artifact"].items() if k != "compute_units"}
    twins = [{**model, "artifact": art}, {**model, "precision": "fp32", "artifact": art}]
    bundle = install(
        home,
        _bundle(models=twins, kind="workflow"),
        kind="workflow",
        download=_Downloads({ARTIFACT_URL: PROGRAM}),
    )
    at = f"versions/{bundle.local_version}"
    assert [(m["dir"], m["compute_units"]) for m in bundle.models] == [
        (f"{at}/models/Street detector", "cpuAndNeuralEngine"),
        (f"{at}/models/Street detector-2", "cpuAndGPU"),
    ]


def test_a_cuda_bundle_keeps_each_models_graph(home: LocalHome) -> None:
    graph = b"onnx bytes"
    model = {
        **_answer()["bundle"]["models"][0],
        "artifact": None,
        "graph": {
            "url": "https://files.test/g.onnx",
            "bytes": len(graph),
            "sha256": hashlib.sha256(graph).hexdigest(),
        },
    }
    bundle = install(
        home,
        _bundle(accelerator="cuda", models=[model]),
        kind="deployment",
        download=_Downloads({"https://files.test/g.onnx": graph}),
    )
    assert bundle.accelerator == "cuda"
    assert (
        _version_dir(bundle) / "models" / "Street detector" / "model.onnx"
    ).read_bytes() == graph
    assert bundle.models[0]["onnx"] == (
        f"versions/{bundle.local_version}/models/Street detector/model.onnx"
    )
    with pytest.raises(LocalInputError, match="no ONNX graph"):
        install(
            home, _bundle(accelerator="cuda"), kind="deployment", download=_Downloads({}), name="x"
        )


def test_a_model_is_on_a_device_once(home: LocalHome) -> None:
    """Under the name it was given; for another kind of device it is another."""
    programs = {ARTIFACT_URL: PROGRAM}
    source = {"type": "model", "id": "m-1", "name": "Street detector"}

    def add(name: str | None = None, **over: Any) -> str:
        answer = _bundle(name="Street detector", source=source, **over)
        made = install(home, answer, kind="model", name=name, download=_Downloads(programs))
        return made.name

    assert add("Dock eyes") == "Dock eyes"
    assert add() == "Dock eyes", "its newest version, where it is"
    with pytest.raises(LocalConflictError, match="already, as 'Dock eyes'") as twice:
        add("Another")
    assert twice.value.code == "already_here" and "models delete" in str(twice.value.fix)
    graph = b"onnx bytes"
    for_a_server = {
        **_answer()["bundle"]["models"][0],
        "artifact": None,
        "graph": {
            "url": "https://files.test/g.onnx",
            "bytes": len(graph),
            "sha256": hashlib.sha256(graph).hexdigest(),
        },
    }
    programs["https://files.test/g.onnx"] = graph
    assert add(accelerator="cuda", models=[for_a_server]) == "Street detector"
    assert [b.name for b in home.bundles("model")] == ["Dock eyes", "Street detector"]


def test_a_graph_that_is_here_is_never_fetched_again(home: LocalHome) -> None:
    """Whichever model, deployment or workflow has it: a workflow of a model that is here brings its graph alone."""
    graph = b"onnx bytes"
    model = {
        **_answer()["bundle"]["models"][0],
        "artifact": None,
        "graph": {
            "url": "https://files.test/g.onnx",
            "bytes": len(graph),
            "sha256": hashlib.sha256(graph).hexdigest(),
        },
    }
    answer = _bundle(accelerator="cuda", models=[model])
    first, again = _Downloads({"https://files.test/g.onnx": graph}), _Downloads({})
    install(home, answer, kind="model", name="Street detector", download=first)
    made = install(home, answer, kind="deployment", name="porch", download=again)
    assert (made.dir / made.models[0]["onnx"]).read_bytes() == graph
    assert len(first.asked) == 1 and not again.asked


def test_a_cuda_graph_is_kept_only_when_its_sha256_is_the_platforms(home: LocalHome) -> None:
    """Every file a pull keeps is checked against the SHA-256 the platform named for it - a CUDA bundle's ONNX graph as
    a Core ML program is. A graph whose bytes are not those, or one the platform named no SHA-256 for (a platform from
    before it did), is refused in words and nothing is installed: no bundle, no half-made folder."""
    graph = b"onnx bytes"
    base = _answer()["bundle"]["models"][0]

    def cuda(sha: str | None) -> LocalBundle:
        model = {
            **base,
            "artifact": None,
            "graph": {"url": "https://files.test/g.onnx", "bytes": len(graph), "sha256": sha},
        }
        return _bundle(accelerator="cuda", models=[model])

    with pytest.raises(LocalInputError, match="did not arrive whole") as mismatch:
        install(
            home,
            cuda("0" * 64),
            kind="deployment",
            download=_Downloads({"https://files.test/g.onnx": graph}),
        )
    assert mismatch.value.code == "artifact_mismatch"
    assert "Nothing was installed" in mismatch.value.message
    downloads = _Downloads({"https://files.test/g.onnx": graph})
    with pytest.raises(LocalInputError, match="named no SHA-256") as unchecked:
        install(home, cuda(None), kind="deployment", download=downloads)
    assert unchecked.value.code == "artifact_unchecked" and downloads.asked == [], (
        "refused before a byte is fetched"
    )
    assert list(home.kind_dir("deployment").iterdir()) == [], "nothing installed, nothing left"
    kept = install(
        home,
        cuda(hashlib.sha256(graph).hexdigest().upper()),
        kind="deployment",
        download=_Downloads({"https://files.test/g.onnx": graph}),
    )
    assert kept.models[0]["sha256"] == hashlib.sha256(graph).hexdigest()


def test_a_pull_end_to_end_waits_fetches_and_keeps(
    client: Client, home: LocalHome, httpx_mock: HTTPXMock
) -> None:
    route = f"{BASE}/api/v1/developer/models/street-detector/local"
    httpx_mock.add_response(
        method="POST",
        url=route,
        status_code=409,
        headers={"Retry-After": "3"},
        json={
            "error": {"code": "model_preparing", "message": "Building its program."},
            "detail": {"error": "model_preparing"},
        },
    )
    httpx_mock.add_response(
        method="POST",
        url=route,
        json=_answer(source={"type": "model", "id": "m-1", "name": "street-detector"}),
    )
    httpx_mock.add_response(method="GET", url=ARTIFACT_URL, content=PROGRAM)
    slept: list[float] = []
    bundle = pull(
        client,
        home,
        "deployment",
        "street-detector",
        model=True,
        name="street",
        inference_config={"confidence": 0.35},
        sleep=slept.append,
    )
    assert slept == [3.0] and bundle.name == "street"
    requests = httpx_mock.get_requests()
    assert [r.method for r in requests] == ["POST", "POST", "GET"]
    assert (
        "X-API-Key" not in requests[2].headers and "x-api-key" not in requests[2].headers
    )  # a capability URL
    # A model's bundle is of its effective version (no version is asked for), named and configured as a create.
    assert json.loads(requests[0].content) == {
        "accelerator": "silicon",
        "name": "street",
        "inference_config": {"confidence": 0.35},
    }
    assert (_version_dir(bundle) / "models" / "Street detector" / "model.mlpackage").is_dir()
    with pytest.raises(LocalInputError, match="kept as a model or as a deployment of it"):
        pull(client, home, "workflow", "x", model=True)


def test_pull_reaches_each_route(client: Client, home: LocalHome, httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(
        method="POST", url=f"{BASE}/api/v1/developer/deployments/street/local", json=_answer()
    )
    httpx_mock.add_response(
        method="POST",
        url=f"{BASE}/api/v1/developer/workflows/gate/local",
        json=_answer(kind="workflow", name="gate"),
    )
    httpx_mock.add_response(method="GET", url=ARTIFACT_URL, content=PROGRAM, is_reusable=True)
    assert pull(client, home, "deployment", "street").name == "Swift Falcon"
    assert pull(client, home, "workflow", "gate").kind == "workflow"


def test_a_bundle_takes_the_artifact_as_the_platform_writes_it() -> None:
    """The artifact's layout is the platform's PACKAGE_LAYOUT, a number (edge_models.py hands the package manifest's
    value through): a pull of a real bundle died on it while the model said text (found live through the local UI,
    2026-11-29)."""
    from pictograph.models.local import LocalBundle

    answer = _answer()
    answer["bundle"]["models"][0]["artifact"]["layout"] = 1
    assert LocalBundle.model_validate(answer["bundle"]).models[0].artifact.layout == 1  # type: ignore[union-attr]


# ------------------------------------------------------------------------------------------------------- offline, mid-pull


def test_switched_offline_while_its_program_is_built_the_next_ask_is_never_sent(
    client: Client, home: LocalHome, httpx_mock: HTTPXMock
) -> None:
    """The platform builds the program (409, Retry-After) and the person switches the device offline while the pull
    waits: no ask after the switch (the asks went on for up to half an hour, then the download)."""
    httpx_mock.add_response(
        method="POST",
        url=f"{BASE}/api/v1/developer/models/street-detector/local",
        status_code=409,
        headers={"Retry-After": "3"},
        json={"error": {"code": "model_preparing", "message": "Building its program."}},
    )

    def switched_offline_meanwhile(_seconds: float) -> None:
        home.set_mode("offline")

    with pytest.raises(LocalConflictError) as refused:
        pull(
            client,
            home,
            "deployment",
            "street-detector",
            model=True,
            sleep=switched_offline_meanwhile,
        )
    assert refused.value.code == "offline" and "offline" in refused.value.message
    assert len(httpx_mock.get_requests()) == 1, "one ask, before the switch"


def test_switched_offline_as_the_bundle_arrives_no_program_is_fetched(
    client: Client, home: LocalHome, httpx_mock: HTTPXMock
) -> None:
    import httpx

    def answered(_request: httpx.Request) -> httpx.Response:
        home.set_mode("offline")  # switched while the platform answered
        return httpx.Response(200, json=_answer())

    httpx_mock.add_callback(
        answered, method="POST", url=f"{BASE}/api/v1/developer/deployments/street/local"
    )
    with pytest.raises(LocalConflictError, match="offline"):
        pull(client, home, "deployment", "street")
    assert [r.method for r in httpx_mock.get_requests()] == ["POST"], "no program fetched"
    assert home.bundles() == []


def test_a_download_under_way_stops_at_its_next_report_once_offline(home: LocalHome) -> None:
    """A program downloading in ranges: switched offline as the first lands, it stops at its next report (the
    ranged download stops its ranges and removes its file), and nothing is kept."""
    ranges: list[int] = []

    class Transport:
        def download_ranged(
            self, _url: str, path: Path, *, expected_size: int, check: Any, progress: Any
        ) -> Path:
            for i in range(3):
                ranges.append(i)  # a range asked for
                if progress is not None:
                    progress((i + 1) * expected_size // 3, expected_size)
            path.write_bytes(PROGRAM)
            check(path)
            return path

    class Deployments:
        def local_bundle(self, _ref: str, **_kw: Any) -> LocalBundle:
            return _bundle()

    class Platform:
        deployments = Deployments()
        _transport = Transport()

    told: list[int] = []

    def progress(_what: str, done: int, _total: int) -> None:
        told.append(done)
        home.set_mode("offline")  # switched as the first range lands

    with pytest.raises(LocalConflictError, match="offline"):
        pull(Platform(), home, "deployment", "street", progress=progress)  # type: ignore[arg-type]
    assert len(told) == 1 and ranges == [0, 1], "stopped at the report after the switch"
    assert home.bundles() == []


def test_pulling_again_keeps_a_settings_file_it_cannot_read_as_it_is(home: LocalHome) -> None:
    """An editor left the bundle's settings.json half-saved: a refresh still pulls, and keeps the file byte for byte
    (the engine refuses it saying why) - never defaults nobody chose, which a running run would take at once."""
    downloads = _Downloads({ARTIFACT_URL: PROGRAM})
    first = install(home, _bundle(), kind="deployment", download=downloads)
    broken = b'{"confidence": 0.5,}\n'
    (first.dir / "settings.json").write_bytes(broken)
    again = install(home, _bundle(), kind="deployment", download=downloads)
    assert (again.dir / "settings.json").read_bytes() == broken
    assert "is not JSON" in (again.settings_error() or "")
