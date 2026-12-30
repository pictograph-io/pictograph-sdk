"""The multi-resource methods must not drift - from their async twins, or away.

``pictograph.pipelines`` was dissolved in 1.69.14: every orchestrator moved onto
the resource that owns its noun. Two properties that used to be enforced by the
module boundary now need asserting mechanically, in the spirit of
``test_loader_device_symmetry.py``:

1. **The module is gone and stays gone.** ``pictograph.pipelines``,
   ``pictograph.workflows`` and ``pictograph.aio.pipelines`` must raise
   ``ImportError``, and every relocated name must be reachable at its new home.
   "workflows" now means exactly one thing in this SDK: ``client.workflows``,
   the node-graph DAG resource.
2. **Signature parity with the async twin.** Where a method exists on both the
   sync and the async resource it must take the same arguments with the same
   defaults. The methods that exist on only one side are enumerated with the
   reason, so a new asymmetry cannot appear silently.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import sys
from typing import Any

import pytest

from pictograph.aio.resources.annotations import AsyncAnnotations
from pictograph.aio.resources.images import AsyncImages
from pictograph.aio.resources.training import AsyncTraining
from pictograph.resources.annotations import Annotations
from pictograph.resources.auto_annotate import AutoAnnotate
from pictograph.resources.images import Images
from pictograph.resources.training import Training


def Client_resource_names() -> set[str]:  # noqa: N802 - reads as a noun at the call site
    """The attributes a real ``Client`` hangs its resources off."""
    from pictograph import Client

    client = Client(api_key="pk_live_" + "0" * 32)
    return {name for name in vars(client) if not name.startswith("_")}


# The approved mapping: what the operation was called, and where it lives now.
RELOCATED: dict[str, tuple[type, str]] = {
    "upload_dataset_from_directory": (Images, "upload_from_directory"),
    "auto_annotate_dataset": (AutoAnnotate, "dataset"),
    "import_coco_annotations": (Annotations, "import_coco"),
    "import_pascal_voc_annotations": (Annotations, "import_pascal_voc"),
    "import_yolo_annotations": (Annotations, "import_yolo"),
    "train_pipeline": (Training, "create"),
}

# Methods with an async twin, as (sync class, async class, name).
TWINNED: tuple[tuple[type, type, str], ...] = (
    (Images, AsyncImages, "upload_from_directory"),
    (Annotations, AsyncAnnotations, "import_coco"),
    (Annotations, AsyncAnnotations, "import_pascal_voc"),
    (Annotations, AsyncAnnotations, "import_yolo"),
    # `Training.create` is genuinely twinned. It landed in _SYNC_ONLY only
    # because the entry it replaced (`from_dataset`, removed 2026-07-31 - training
    # is EXPORT-driven) really was sync-only.
    (Training, AsyncTraining, "create"),
)

# Arguments that legitimately belong to ONE side of a twin, with the reason.
# Anything else appearing on one and not the other is a defect this test catches.
_JUSTIFIED_ASYMMETRIES: dict[str, str] = {}


def _params(fn: Any) -> dict[str, inspect.Parameter]:
    return dict(inspect.signature(fn).parameters)


class TestTheModuleIsGone:
    @pytest.mark.parametrize(
        "module", ["pictograph.pipelines", "pictograph.workflows", "pictograph.aio.pipelines"]
    )
    def test_the_dissolved_packages_do_not_import(self, module: str) -> None:
        with pytest.raises(ImportError):
            importlib.import_module(module)

    @pytest.mark.parametrize(("old", "target"), sorted(RELOCATED.items()))
    def test_every_relocated_operation_exists_at_its_new_home(
        self, old: str, target: tuple[type, str]
    ) -> None:
        cls, name = target
        method = getattr(cls, name, None)
        assert callable(method), f"{old} was moved to {cls.__name__}.{name}, which is missing"

    @pytest.mark.parametrize("old", sorted(RELOCATED))
    def test_the_old_name_is_reachable_from_nowhere_under_pictograph(self, old: str) -> None:
        """Not "the classes don't have it" - that was never possible for a free
        function, so it passed on the pre-change build too and proved nothing.

        This walks every already-imported ``pictograph.*`` module and fails if ANY
        of them still exposes the old name, which is what a compatibility shim
        left behind anywhere would look like.
        """
        import pictograph  # noqa: F401 - importing the package populates sys.modules

        offenders = [
            name
            for name, module in sorted(sys.modules.items())
            if name == "pictograph" or name.startswith("pictograph.")
            if module is not None and getattr(module, old, None) is not None
        ]
        assert not offenders, f"{old} is still reachable from {offenders}"

    def test_pipelines_is_not_an_attribute_of_the_package(self) -> None:
        """``import pictograph.pipelines`` raising is not the whole story - a
        lazy ``__getattr__`` or a re-export would still hand it out."""
        import pictograph

        assert "pipelines" not in dir(pictograph)
        assert "workflows" not in dir(pictograph)
        assert not hasattr(pictograph, "pipelines")
        assert not hasattr(pictograph, "workflows")

    @pytest.mark.parametrize(
        "submodule",
        [
            "pictograph.pipelines.upload",
            "pictograph.pipelines.annotate",
            "pictograph.pipelines.augment",
            "pictograph.pipelines.tile",
            "pictograph.pipelines.train",
            "pictograph.pipelines.import_annotations",
            "pictograph.workflows.upload",
            "pictograph.workflows.train",
            "pictograph.aio.pipelines.upload",
            "pictograph.aio.pipelines.import_annotations",
        ],
    )
    def test_the_deep_submodule_paths_are_gone_too(self, submodule: str) -> None:
        """``pictograph.workflows`` registered its submodules in ``sys.modules`` by
        hand, so the package raising is not proof the deep paths do."""
        with pytest.raises(ImportError):
            importlib.import_module(submodule)

    def test_workflows_now_names_only_the_dag_resource(self) -> None:
        """The collision this change exists to remove: BOTH halves are the test.

        Asserting only that the DAG resource still works passed on the pre-change
        build too - back when `pictograph.workflows` also existed, which was the
        entire problem.
        """
        import pictograph
        from pictograph.resources.workflows import Workflows

        with pytest.raises(ImportError):
            importlib.import_module("pictograph.workflows")
        assert not hasattr(pictograph, "workflows")
        # ...and the one surviving meaning is intact.
        assert hasattr(Workflows, "run"), "client.workflows must still be the DAG resource"
        assert "workflows" in Client_resource_names()


class TestAsyncTwinParity:
    @pytest.mark.parametrize(("sync_cls", "async_cls", "name"), TWINNED)
    def test_neither_twin_has_an_unjustified_extra_argument(
        self, sync_cls: type, async_cls: type, name: str
    ) -> None:
        sync, aio = _params(getattr(sync_cls, name)), _params(getattr(async_cls, name))
        unexplained = (set(sync) ^ set(aio)) - set(_JUSTIFIED_ASYMMETRIES)
        assert not unexplained, (
            f"{sorted(unexplained)} is on one of {sync_cls.__name__}.{name} / "
            f"{async_cls.__name__}.{name} and not the other with no stated reason. "
            f"Either add it to both, or record why it cannot exist on one in "
            f"_JUSTIFIED_ASYMMETRIES."
        )

    @pytest.mark.parametrize(("sync_cls", "async_cls", "name"), TWINNED)
    def test_the_shared_arguments_have_identical_defaults(
        self, sync_cls: type, async_cls: type, name: str
    ) -> None:
        """A shared name that means the same thing must also DEFAULT the same way -
        otherwise the twins diverge for anyone who does not pass it."""
        sync, aio = _params(getattr(sync_cls, name)), _params(getattr(async_cls, name))
        mismatched = {
            arg: (sync[arg].default, aio[arg].default)
            for arg in set(sync) & set(aio)
            if sync[arg].default != aio[arg].default
        }
        assert not mismatched, f"{name}: shared arguments defaulting differently: {mismatched}"

    @pytest.mark.parametrize(("sync_cls", "async_cls", "name"), TWINNED)
    def test_the_shared_arguments_keep_their_order_and_kind(
        self, sync_cls: type, async_cls: type, name: str
    ) -> None:
        """Positional arguments must stay positional, in the same order - a caller
        porting sync → async rewrites ``await``, not their argument list."""
        positional = [
            (arg, p.kind)
            for arg, p in _params(getattr(sync_cls, name)).items()
            if p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
        ]
        aio_positional = [
            (arg, p.kind)
            for arg, p in _params(getattr(async_cls, name)).items()
            if p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
        ]
        assert positional == aio_positional

    @pytest.mark.parametrize(("sync_cls", "async_cls", "name"), TWINNED)
    def test_the_async_twin_is_actually_a_coroutine(
        self, sync_cls: type, async_cls: type, name: str
    ) -> None:
        assert inspect.iscoroutinefunction(getattr(async_cls, name))
        assert not inspect.iscoroutinefunction(getattr(sync_cls, name))


class TestReportTypesTravelledWithTheirMethods:
    """The report a method returns must be importable from the module that method
    now lives in - a caller annotating a variable should not have to remember a
    package that no longer exists."""

    @pytest.mark.parametrize(
        ("module", "names"),
        [
            (
                "pictograph.resources.images",
                ["UploadReport", "UploadFailure"],
            ),
            (
                "pictograph.resources.auto_annotate",
                ["AnnotateReport", "AnnotationFailure", "AnnotateMode"],
            ),
            (
                "pictograph.resources.annotations",
                ["AnnotationImportReport", "AnnotationImportFailure"],
            ),
        ],
    )
    def test_report_types_live_beside_their_method(self, module: str, names: list[str]) -> None:
        mod = importlib.import_module(module)
        for name in names:
            assert hasattr(mod, name), f"{module} is missing {name}"

    @pytest.mark.parametrize(
        "name",
        [
            "UploadReport",
            "UploadFailure",
            "AnnotateReport",
            "AnnotationFailure",
            "AnnotateMode",
            "AnnotationImportReport",
            "AnnotationImportFailure",
        ],
    )
    def test_report_types_are_also_top_level_exports(self, name: str) -> None:
        """They were importable from ``pictograph.pipelines`` before; with that gone
        the top-level namespace is their stable home."""
        import pictograph

        assert name in pictograph.__all__
        assert hasattr(pictograph, name)


class TestWhatWentStaysGone:
    """Removed in 1.70.35: converting label files (an export comes in any format), augmenting and tiling a dataset (other
    libraries do both), and two lists of tools for agents (the MCP server does the work itself)."""

    @pytest.mark.parametrize(
        "module",
        ["formats", "augment", "tile", "agents", "resources.tools", "models.tool"],
    )
    def test_its_module_is_gone(self, module: str) -> None:
        # A checkout that pulled the removal keeps the folder for the bytecode in it, and Python
        # takes such a folder for an empty namespace: a spec, with no file behind it.
        spec = importlib.util.find_spec(f"pictograph.{module}")
        assert spec is None or spec.origin is None, spec

    @pytest.mark.parametrize("name", ["Augmenter", "Toolkit", "REGISTRY", "ToolCard", "TileReport"])
    def test_its_name_is_gone(self, name: str) -> None:
        import pictograph

        assert name not in pictograph.__all__
        assert not hasattr(pictograph, name)

    def test_no_client_and_no_command_offers_it(self) -> None:
        import typer.main

        from pictograph.cli._app import app

        assert "tools" not in Client_resource_names()
        assert not {"augment", "tile"} & set(dir(Images))
        assert not {"augment", "tile", "tools"} & set(typer.main.get_command(app).commands)  # type: ignore[attr-defined]
