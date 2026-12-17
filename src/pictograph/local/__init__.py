"""Pictograph local: a deployment or a workflow on your own machine, offline (ROADMAP Program P).

The platform is asked once - for the compiled PRT spec and each model's program (``pull``) - and every run after is
local: the source (a camera, an RTSP stream, a video file), the inference, the look and the log. The CLI is
``pictograph local ...``; this package is what it is made of.

- :class:`LocalHome` - where things are kept: ``~/.pictograph/local/`` (``PICTOGRAPH_LOCAL_HOME``).
- :class:`Bundle` - one deployment's or workflow's bundle (``bundle.json``, ``spec.json``, ``configs.json``,
  ``visualization.json``, ``settings.json``, ``models/<name>/``).
- :func:`pull` - a bundle from the platform (the 409 ``model_preparing`` wait included), its programs fetched,
  checked and unpacked.
- :func:`find_engine` / :class:`EngineProcess` - the engine (``PICTOGRAPH_LOCAL_ENGINE``), launched with its stdin
  held open so it ends with its caller.
- :class:`Hub` - the local UI and its API on 127.0.0.1.
- :func:`read_records` / :func:`run_log_page` / :func:`read_summary` - a run's log, in the cloud log's ONE record
  shape and in the app's Run log pages.

Every failure is one of the SDK's own exceptions (:mod:`pictograph.local._errors`).
"""

from __future__ import annotations

from pictograph.local._bundle import Bundle, check_name, check_source
from pictograph.local._engine import EngineProcess, find_engine
from pictograph.local._errors import (
    EngineError,
    EngineNotFoundError,
    LocalConflictError,
    LocalInputError,
    LocalNotFoundError,
)
from pictograph.local._hub import Hub
from pictograph.local._logfiles import RunFolder
from pictograph.local._pull import pull
from pictograph.local._records import Context, Query, query_of, read_page as read_records
from pictograph.local._runlog import read_summary, run_log_page
from pictograph.local._store import LocalHome

__all__ = [
    "Bundle",
    "Context",
    "EngineError",
    "EngineNotFoundError",
    "EngineProcess",
    "Hub",
    "LocalConflictError",
    "LocalHome",
    "LocalInputError",
    "LocalNotFoundError",
    "Query",
    "RunFolder",
    "check_name",
    "check_source",
    "find_engine",
    "pull",
    "query_of",
    "read_records",
    "read_summary",
    "run_log_page",
]
