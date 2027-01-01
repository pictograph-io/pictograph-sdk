"""The pictures of a run an agent may still ask for: every one of the last seconds, fewer the older they get, and one of
each thing that happened.

A picture and the answer to its frame arrive apart (the engine sends a frame's answer, then its picture); the album
pairs them by the frame's number. It holds at most ``most_bytes``: past it the oldest go first, those of nothing in
particular before those of something that happened.
"""

from __future__ import annotations

import threading
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Collection

    from pictograph.mcp._history import Scene

#: How close pictures of an age may be to each other: (up to this many seconds old, at least this far apart).
SPACING = ((2.0, 0.0), (30.0, 0.2), (300.0, 1.0), (float("inf"), 10.0))
#: How near a moment a picture must be to be the picture of it.
NEAR_S = 0.35
MOST_BYTES = 128 * 1024 * 1024
#: Answers kept for the pictures still to come.
_SCENES = 300
#: How old a moment is when its picture is chosen: by then the one after it has come too.
_SETTLED_S = 0.5


@dataclass
class Picture:
    """One frame: its JPEG, when it was, and what was seen in it."""

    index: int
    t: float
    jpeg: bytes
    width: int
    height: int
    scene: Scene | None = None
    kept: bool = False  # of something that happened


class Album:
    """A run's pictures, by the stream's time."""

    def __init__(self, most_bytes: int = MOST_BYTES) -> None:
        self._most = most_bytes
        self._lock = threading.Lock()
        self._pictures: list[Picture] = []
        self._scenes: OrderedDict[int, Scene] = OrderedDict()
        self._moments: deque[tuple[float, Collection[int]]] = deque(maxlen=1_000)
        self._thinned = 0.0

    def answer(self, scene: Scene) -> None:
        """A frame's answer: what its picture, when it comes, is a picture of."""
        with self._lock:
            self._scenes[scene.index] = scene
            while len(self._scenes) > _SCENES:
                self._scenes.popitem(last=False)
            for p in reversed(self._pictures[-8:]):
                if p.index == scene.index and p.scene is None:
                    p.scene, p.t = scene, scene.t

    def add(self, index: int, jpeg: bytes, width: int, height: int, t: float) -> None:
        """A frame's picture (``t``: when, if its answer has not come yet)."""
        with self._lock:
            scene = self._scenes.get(index)
            at = scene.t if scene is not None else t
            self._pictures.append(Picture(index, at, jpeg, width, height, scene))
            if at - self._thinned >= 1.0:
                self._thin(at)

    def restart(self) -> None:
        """The run begins again, its frames numbered from 0: the answers held belong to the one before."""
        with self._lock:
            self._scenes.clear()

    def keep(self, t: float, *, about: Collection[int] = ()) -> None:
        """Something happened at ``t``, to these objects: its picture outlasts its neighbours."""
        with self._lock:
            self._moments.append((t, about))

    def at(self, t: float, near: float = NEAR_S, *, about: Collection[int] = ()) -> Picture | None:
        """The picture nearest a moment, or None when none is within ``near`` of it. ``about``: the objects it is of. One
        they are in goes before a nearer one without them: there are fewer pictures than answers, and the nearest to the
        moment a car came into view may be the road before it."""
        with self._lock:
            return self._nearest(t, near, about)

    def _nearest(self, t: float, near: float, about: Collection[int]) -> Picture | None:
        def rank(p: Picture) -> tuple[int, float]:
            there = {s.track for s in p.scene.seen} if about and p.scene is not None else set()
            return sum(track not in there for track in about), abs(p.t - t)

        return min((p for p in self._pictures if abs(p.t - t) <= near), key=rank, default=None)

    def newest(self) -> Picture | None:
        with self._lock:
            return self._pictures[-1] if self._pictures else None

    def over(self, a: float, b: float, most: int) -> list[Picture]:
        """Up to ``most`` pictures spread evenly from ``a`` to ``b``, the first and the last of them included."""
        with self._lock:
            between = [p for p in self._pictures if a - 0.05 <= p.t <= b + 0.05]
        if len(between) <= most:
            return between
        if most <= 1:
            return between[len(between) // 2 : len(between) // 2 + 1]
        out: list[Picture] = []
        for i in range(most):
            want = a + (b - a) * i / (most - 1)
            best = min(between, key=lambda p: abs(p.t - want))
            if not out or best is not out[-1]:
                out.append(best)
        return out

    @property
    def span(self) -> tuple[float, float] | None:
        """From when to when it has pictures."""
        with self._lock:
            return (self._pictures[0].t, self._pictures[-1].t) if self._pictures else None

    def __len__(self) -> int:
        return len(self._pictures)

    def _thin(self, now: float) -> None:
        self._thinned = now
        while self._moments and now - self._moments[0][0] >= _SETTLED_S:
            t, about = self._moments.popleft()
            found = self._nearest(t, NEAR_S, about)
            if found is not None:
                found.kept = True
        out: list[Picture] = []
        last = float("-inf")
        for p in self._pictures:
            gap = next(g for age, g in SPACING if now - p.t <= age)
            if p.kept or p.t - last >= gap - 1e-6:
                out.append(p)
                last = p.t
        size = sum(len(p.jpeg) for p in out)
        for kept in (False, True):
            i = 0
            while size > self._most and i < len(out) - 1:
                if out[i].kept == kept:
                    size -= len(out.pop(i).jpeg)
                else:
                    i += 1
        self._pictures = out


__all__ = ["MOST_BYTES", "NEAR_S", "Album", "Picture"]
