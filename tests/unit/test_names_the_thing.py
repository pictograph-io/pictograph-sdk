"""What the SDK says names its thing (Noah, 2026-12-28: "using "it" ambiguously as a shorthand for many things when a more
specific noun would be clearer ... Please hunt for and fix these").

Read here: every string the package can say (the CLI's lines, the errors, the MCP server's answers) and the help of the
public classes and methods an editor shows. Two shapes are never right in words that are read on their own: a sentence that
starts with It or Its, and a command whose object is it. The app, core and the documentation hold themselves to the same
rule (.claude/rules/design-system.md).

And a thing goes by its name alone (REFERENCE_LANGUAGE.md R1): "name or id" sends people looking for an id they never need.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator

SDK = Path(__file__).resolve().parents[2] / "src" / "pictograph"
#: Code of others, carried as it is.
VENDORED = re.compile(r"/_(rfdetr|yolox|anomaly|wrappers)/")
LOG = re.compile(r"\.(debug|info|warning|error|exception|critical)$|^warnings\.warn$")
#: The modules whose docstrings are the public help.
PUBLIC = (
    *sorted((SDK / "resources").glob("[a-z]*.py")),
    *sorted((SDK / "aio" / "resources").glob("[a-z]*.py")),
    SDK / "resources" / "_deployment_client.py",
    SDK / "resources" / "_deployment_stream.py",
    SDK / "client.py",
    SDK / "aio" / "client.py",
    SDK / "exceptions.py",
    SDK / "inference" / "__init__.py",
    SDK / "inference" / "results.py",
)
VAGUE = re.compile(r"^(?:It|Its|It's|It'll)\s|^[A-Z][a-z]+(?:-[a-z]+)? (?:it|its|itself)(?![\w'])")
#: "name or id", "its name or its UUID", "this name/id", "(a UUID also works)", "An id is accepted too".
OR_AN_ID = re.compile(
    r"\b(?:name|slug|email)\b\W{0,3}(?:or\s+|/)(?:(?:its|the|an|a)\s+)?(?:id|uuid)s?\b"
    r"|\b(?:id|uuid)s?\s+(?:also\s+works?|works?\s+too|(?:is|are)\s+(?:also\s+)?accepted|works?\))",
    re.IGNORECASE,
)


def _text(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, str) else None
    if isinstance(node, ast.JoinedStr):
        return "".join(
            (_text(v) or "") if isinstance(v, ast.Constant) else "{..}" for v in node.values
        )
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _text(node.left), _text(node.right)
        return None if left is None and right is None else (left or "{..}") + (right or "{..}")
    return None


def _strings(tree: ast.AST) -> Iterator[tuple[int, str]]:
    """Every string but a bare one (a docstring) and a log call's."""
    if isinstance(tree, ast.Expr) and isinstance(tree.value, ast.Constant):
        return
    if isinstance(tree, ast.Call) and LOG.search(ast.unparse(tree.func)):
        return
    text = _text(tree)
    if text is not None:
        yield tree.lineno, text  # type: ignore[attr-defined]
        return
    for child in ast.iter_child_nodes(tree):
        yield from _strings(child)


def _help(tree: ast.AST) -> Iterator[tuple[int, str]]:
    kinds = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    for node in ast.walk(tree):
        if isinstance(node, kinds) and not getattr(node, "name", "public").startswith("_"):
            text = ast.get_docstring(node)
            if text:
                yield getattr(node, "lineno", 1), text


def vague(text: str) -> list[str]:
    """The sentences of ``text`` that leave "it" to be guessed: a paragraph's, an argument's, a bullet's."""
    parts = re.split(r"(?<=[.!?])\s+|\n\s*\n|\n\s*[-*] |(?:^|\n)\s*[\w`*]+: ", text)
    sentences = (re.sub(r"\s+", " ", s).strip() for s in parts)
    return [s for s in sentences if VAGUE.match(s)]


def test_no_string_the_package_says_leaves_it_to_be_guessed() -> None:
    read, wrong = 0, []
    for path in sorted(SDK.rglob("*.py")):
        if VENDORED.search(path.as_posix()):
            continue
        for line, text in _strings(ast.parse(path.read_text())):
            read += 1
            wrong += [f"{path.relative_to(SDK)}:{line}: {s[:140]}" for s in vague(text)]
    assert read > 5_000, "the walk reads the source"
    assert not wrong, "say the noun: the model, the run, the image ...\n" + "\n".join(wrong)


def test_no_public_help_leaves_it_to_be_guessed() -> None:
    wrong = [
        f"{path.relative_to(SDK)}:{line}: {s[:140]}"
        for path in PUBLIC
        for line, text in _help(ast.parse(path.read_text()))
        for s in vague(text)
    ]
    assert not wrong, "say the noun: the model, the run, the image ...\n" + "\n".join(wrong)


@pytest.mark.parametrize(
    "text",
    [
        "Create a workflow.\n\nIts endpoint is deployed once\nthe workflow runs.",
        "Args:\n    region: Its region.\n    name: The name.",
        "Revoke a key for good. It cannot be undone.",
        "Not a public model. Name it as 'org/model'.",
    ],
)
def test_a_vague_sentence_is_known(text: str) -> None:
    assert vague(text)


def test_a_clear_one_passes() -> None:
    assert not vague("The deployment runs until you pause it.\n\nArgs:\n    name: The new name.")


def test_a_thing_goes_by_its_name_alone() -> None:
    """Old scripts' ids are still taken, and nothing the package says offers one where a name does."""
    said = [
        (path, line, text)
        for path in sorted(SDK.rglob("*.py"))
        if not VENDORED.search(path.as_posix())
        for line, text in _strings(ast.parse(path.read_text()))
    ]
    shown = [(p, line, text) for p in PUBLIC for line, text in _help(ast.parse(p.read_text()))]
    assert len(said) > 5_000, "the walk reads the source"
    assert len(shown) > 500, "the walk reads the public help"
    wrong = [
        f"{path.relative_to(SDK)}:{line}: {found.group(0)!r}"
        for path, line, text in (*said, *shown)
        if (found := OR_AN_ID.search(text))
    ]
    assert not wrong, "name the thing alone:\n" + "\n".join(wrong)


@pytest.mark.parametrize(
    "text",
    [
        "Workflow name or id.",
        "One argument: its name, or its UUID.",
        "No dataset with this name/id in your org.",
        "Deployment name (a UUID also works).",
        "Dataset NAME whose images to list. An id is\n accepted too.",
        "A trained model by name (a UUID works), or None.",
    ],
)
def test_an_id_beside_a_name_is_known(text: str) -> None:
    assert OR_AN_ID.search(text)


def test_an_id_where_there_is_no_name_passes() -> None:
    assert not OR_AN_ID.search("Fetch one job, by its id. A run's name identifies the run.")
