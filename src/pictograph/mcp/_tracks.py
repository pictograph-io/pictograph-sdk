"""Following objects a model found but did not track: which box of this frame is which object of the last.

A workflow with a tracker numbers its objects; a deployed model answers each frame alone, so the history follows
them itself. One pass a frame: every (object, box) pair is scored by how much the box overlaps where the object should be by
now (its last box moved at its own speed), the best pairs first; a small or fast object whose boxes no longer overlap is
still matched by its class when it is close enough. Boxes are fractions of the frame, ``(x, y, w, h)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

Box = tuple[float, float, float, float]

#: The least overlap that is a match on its own.
MIN_IOU = 0.2
#: How far a box of the same class may be from where it was expected, in its own diagonals.
NEAR = 0.6
#: What counts as the diagonal of a single point, in fractions of the frame.
POINT = 0.06


def iou(a: Box, b: Box) -> float:
    """How much two boxes overlap, 0 to 1."""
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    both = w * h
    return both / (a[2] * a[3] + b[2] * b[3] - both)


@dataclass
class _Object:
    box: Box
    name: str
    at: float
    vx: float = 0.0
    vy: float = 0.0

    def expected(self, t: float) -> Box:
        dt = t - self.at
        return (self.box[0] + self.vx * dt, self.box[1] + self.vy * dt, self.box[2], self.box[3])


def _score(obj: _Object, name: str, box: Box, t: float) -> float:
    """How well a box fits an object: over 1 when they overlap, 0 to 1 when they are only near, 0 for no match."""
    there = obj.expected(t)
    over = iou(there, box)
    if over >= MIN_IOU:
        return 1.0 + over + (0.1 if name == obj.name else 0.0)
    if name != obj.name:
        return 0.0
    size = (math.hypot(there[2], there[3]) + math.hypot(box[2], box[3])) / 2 or POINT
    apart = math.hypot(
        there[0] + there[2] / 2 - box[0] - box[2] / 2, there[1] + there[3] / 2 - box[1] - box[3] / 2
    )
    reach = NEAR * size
    return 1.0 - apart / reach if apart < reach else 0.0


class Follower:
    """Numbers objects from 1, in the order they are first seen; an object unseen for ``gone_s`` is forgotten."""

    def __init__(self, gone_s: float = 1.0) -> None:
        self._gone_s = gone_s
        self._objects: dict[int, _Object] = {}
        self._next = 1

    def follow(self, t: float, seen: Sequence[tuple[str, Box]]) -> list[int]:
        """The number of each box's object at time ``t``."""
        for n in [n for n, o in self._objects.items() if t - o.at > self._gone_s]:
            del self._objects[n]
        pairs = sorted(
            (
                (score, n, i)
                for n, o in self._objects.items()
                for i, (name, box) in enumerate(seen)
                if (score := _score(o, name, box, t)) > 0
            ),
            key=lambda p: (-p[0], p[1], p[2]),
        )
        found: dict[int, int] = {}
        taken: set[int] = set()
        for _, n, i in pairs:
            if n in taken or i in found:
                continue
            taken.add(n)
            found[i] = n
            self._move(self._objects[n], t, *seen[i])
        out = []
        for i, (name, box) in enumerate(seen):
            if i not in found:
                found[i] = self._next
                self._objects[self._next] = _Object(box, name, t)
                self._next += 1
            out.append(found[i])
        return out

    @staticmethod
    def _move(obj: _Object, t: float, name: str, box: Box) -> None:
        dt = t - obj.at
        if dt > 0:
            vx = (box[0] + box[2] / 2 - obj.box[0] - obj.box[2] / 2) / dt
            vy = (box[1] + box[3] / 2 - obj.box[1] - obj.box[3] / 2) / dt
            obj.vx += 0.5 * (vx - obj.vx)
            obj.vy += 0.5 * (vy - obj.vy)
        obj.box, obj.name, obj.at = box, name, t
