# Copyright 2022 Darwin Bautista (PARSeq: https://github.com/baudm/parseq, strhub/models/parseq)
# Copyright 2019 Ross Wightman (timm's VisionTransformer, whose layout the encoder has)
# SPDX-License-Identifier: Apache-2.0
#
# Modified by Pictograph (2026-12-29): PARSeq at commit 1902db0 as one plain torch.nn definition, without timm or
# Lightning; keys and values made once; the picture's normalization inside; `Reader`, its form for exports. See NOTICE.
"""PARSeq: a picture of one line of text -> the text, a character at a time.

A vision transformer reads the picture into tokens; one decoder layer asks them for each character. A position's query sees the
characters it is allowed to (all before it, or all but itself), so one network reads left to right, reads every position at once,
and corrects a reading it is given:

- ``accurate``: a character at a time, each seeing the ones before it, then every position once more with the whole reading in view.
- ``single``: every position at once from nothing, then twice more with the reading in view. Quicker on some hosts, a little worse.

In: ``(B, 3, H, W)`` RGB in [0, 1], the picture stretched to the network's size. Out: ``(B, steps, characters + 1)`` logits, index 0
the end of the text, index ``i`` the alphabet's character ``i - 1``.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812


class Size(NamedTuple):
    """One of the released networks."""

    width: int
    encoder_heads: int
    decoder_heads: int


SIZES: dict[str, Size] = {"tiny": Size(192, 3, 6), "small": Size(384, 6, 12)}
DEPTH = 12
PATCH = (4, 8)

#: How a reading is made (above).
FORMS = ("accurate", "single")

#: What closes a place to a query. Finite: half precision has no infinity to add.
CLOSED = -1e4


class Attention(nn.Module):
    """``nn.MultiheadAttention``'s arithmetic with the keys and values made by the caller, once."""

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads, self.each = heads, width // heads
        self.q, self.k, self.v, self.out = (nn.Linear(width, width) for _ in range(4))

    def _apart(self, x: Tensor) -> Tensor:
        parts: Tensor = x.reshape(-1, x.shape[1], self.heads, self.each).transpose(1, 2)
        return parts

    def keys(self, x: Tensor) -> tuple[Tensor, Tensor]:
        return self._apart(self.k(x)), self._apart(self.v(x))

    def forward(
        self,
        x: Tensor,
        keys: tuple[Tensor, Tensor],
        bias: Tensor | None = None,
        dropout: float = 0.0,
    ) -> Tensor:
        seen = attend(self._apart(self.q(x)), *keys, self.each, bias, dropout)
        out: Tensor = self.out(seen.transpose(1, 2).reshape(-1, x.shape[1], self.heads * self.each))
        return out


def attend(
    q: Tensor, k: Tensor, v: Tensor, each: int, bias: Tensor | None = None, dropout: float = 0.0
) -> Tensor:
    """Written out, so that every host multiplies the same things."""
    weight = (q @ k.transpose(-2, -1)) * each**-0.5
    if bias is not None:
        weight = weight + bias
    weight = weight.softmax(-1)
    if dropout > 0:
        weight = F.dropout(weight, dropout)
    seen: Tensor = weight @ v
    return seen


class Block(nn.Module):
    """One block of the encoder (timm's, pre-norm)."""

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads, self.each = heads, width // heads
        self.norm1, self.norm2 = nn.LayerNorm(width, eps=1e-6), nn.LayerNorm(width, eps=1e-6)
        self.qkv, self.proj = nn.Linear(width, width * 3), nn.Linear(width, width)
        self.fc1, self.fc2 = nn.Linear(width, width * 4), nn.Linear(width * 4, width)

    def forward(self, x: Tensor) -> Tensor:
        n = x.shape[1]
        q, k, v = (
            self.qkv(self.norm1(x))
            .reshape(-1, n, 3, self.heads, self.each)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        x = x + self.proj(
            attend(q, k, v, self.each).transpose(1, 2).reshape(-1, n, self.heads * self.each)
        )
        out: Tensor = x + self.fc2(F.gelu(self.fc1(self.norm2(x))))
        return out


class PARSeq(nn.Module):
    """The network, as it is trained. ``characters`` is the alphabet's length, ``steps`` the longest text and its end."""

    def __init__(
        self,
        size: str = "small",
        *,
        characters: int,
        steps: int,
        input_size: tuple[int, int] = (32, 128),
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if size not in SIZES:
            raise ValueError(f"PARSeq comes in {', '.join(SIZES)}, not {size!r}")
        height, width_px = input_size
        if height % PATCH[0] or width_px % PATCH[1]:
            raise ValueError(
                f"PARSeq's picture is a multiple of {PATCH[0]} high and of {PATCH[1]} wide, not {height}x{width_px}"
            )
        width, encoder_heads, decoder_heads = SIZES[size]
        self.size, self.width, self.steps, self.characters = size, width, steps, characters
        self.input_size, self.dropout = (height, width_px), dropout
        self.end, self.start, self.pad = 0, characters + 1, characters + 2
        self.patch = nn.Conv2d(3, width, PATCH, PATCH)
        self.places = nn.Parameter(
            torch.zeros(1, (height // PATCH[0]) * (width_px // PATCH[1]), width)
        )
        self.blocks = nn.ModuleList(Block(width, encoder_heads) for _ in range(DEPTH))
        self.norm = nn.LayerNorm(width, eps=1e-6)
        self.read_text, self.read_picture = (
            Attention(width, decoder_heads),
            Attention(width, decoder_heads),
        )
        self.fc1, self.fc2 = nn.Linear(width, width * 4), nn.Linear(width * 4, width)
        self.norm1, self.norm2, self.norm_q, self.norm_c, self.norm_out = (
            nn.LayerNorm(width, eps=1e-5) for _ in range(5)
        )
        self.head = nn.Linear(width, characters + 1)
        self.embed = nn.Embedding(characters + 3, width)
        self.queries = nn.Parameter(torch.zeros(1, steps, width))

    def _drop(self, x: Tensor) -> Tensor:
        return F.dropout(x, self.dropout) if self.training and self.dropout > 0 else x

    def look(self, images: Tensor) -> tuple[Tensor, Tensor]:
        """The picture, read once: the keys and values every character asks."""
        x = self.patch(images * 2.0 - 1.0).flatten(2).transpose(1, 2) + self.places
        for block in self.blocks:
            x = block(x)
        return self.read_picture.keys(self.norm(x))

    def text(self, tokens: Tensor) -> tuple[Tensor, Tensor]:
        """The characters so far as keys and values. The first is the start, which has no place of its own."""
        x = math.sqrt(self.width) * self.embed(tokens)
        if tokens.shape[1] > 1:
            x = torch.cat([x[:, :1], x[:, 1:] + self.queries[:, : tokens.shape[1] - 1]], 1)
        return self.read_text.keys(self.norm_c(self._drop(x)))

    def ask(
        self,
        queries: Tensor,
        text: tuple[Tensor, Tensor],
        picture: tuple[Tensor, Tensor],
        bias: Tensor | None = None,
    ) -> Tensor:
        """The logits of the places ``queries`` stand for, given the characters ``bias`` leaves open to each."""
        p = self.dropout if self.training else 0.0
        x = queries + self._drop(self.read_text(self.norm_q(queries), text, bias, p))
        x = x + self._drop(self.read_picture(self.norm1(x), picture, None, p))
        x = x + self._drop(self.fc2(self._drop(F.gelu(self.fc1(self.norm2(x))))))
        out: Tensor = self.head(self.norm_out(x))
        return out

    def _again(self, logits: Tensor, picture: tuple[Tensor, Tensor]) -> Tensor:
        """Every place once more, each with the whole reading but itself in view."""
        b, n = logits.shape[:2]
        tokens = torch.cat(
            [logits.new_full((b, 1), self.start, dtype=torch.long), logits[:, :-1].argmax(-1)], 1
        )
        ended = (tokens == self.end).cumsum(-1) > 0
        itself = torch.diag(torch.ones(n - 1, dtype=torch.bool, device=logits.device), 1)
        closed = itself[None] | ended[:, None, :]
        bias = logits.new_zeros(closed.shape).masked_fill(closed, CLOSED)[:, None]
        return self.ask(self.queries[:, :n].expand(b, -1, -1), self.text(tokens), picture, bias)

    @torch.no_grad()
    def read(self, images: Tensor, form: str = "accurate") -> Tensor:
        """The logits of a reading, as every host makes it; stops once every text of the batch has ended."""
        return self.read_from(self.look(images), form)

    @torch.no_grad()
    def read_from(self, picture: tuple[Tensor, Tensor], form: str = "accurate") -> Tensor:
        """:meth:`read`, for pictures already looked at."""
        b, device = picture[0].shape[0], picture[0].device
        start = torch.full((b, 1), self.start, dtype=torch.long, device=device)
        queries = self.queries.expand(b, -1, -1)
        k, v = self.text(start)
        if form == "single":
            logits = self._again(self.ask(queries, (k, v), picture), picture)
            return self._again(logits, picture)
        if form != "accurate":
            raise ValueError(f"a reading is one of {', '.join(FORMS)}, not {form!r}")
        rows: list[Tensor] = []
        over = torch.zeros(b, dtype=torch.bool, device=device)
        for i in range(self.steps):
            rows.append(self.ask(queries[:, i : i + 1], (k, v), picture))
            said = rows[-1].argmax(-1)
            over |= said[:, 0] == self.end
            if i + 1 == self.steps or bool(over.all()):
                break
            x = math.sqrt(self.width) * self.embed(said) + self.queries[:, i : i + 1]
            nk, nv = self.read_text.keys(self.norm_c(x))
            k, v = torch.cat([k, nk], 2), torch.cat([v, nv], 2)
        return self._again(torch.cat(rows, 1), picture)


class Reader(nn.Module):
    """The same reading as a graph every runtime takes whole: no integer, no lookup, no loop that depends on the picture.

    The character a step chose travels as a row over the alphabet, 1 at the highest, and its embedding is that row times the table;
    what comes after the end is closed by a product with a triangle of ones. A browser and an Apple Neural Engine have nothing left
    for the processor. Two characters exactly as high, which half precision can make them, share the row. ``batch`` fixes the
    number of pictures (Core ML); without it the graph takes any.
    """

    start_k: Tensor
    start_v: Tensor
    table: Tensor
    after: Tensor
    itself: Tensor
    asked: Tensor
    first: Tensor

    def __init__(self, net: PARSeq, form: str = "accurate", batch: int | None = None) -> None:
        super().__init__()
        if form not in FORMS:
            raise ValueError(f"a reading is one of {', '.join(FORMS)}, not {form!r}")
        self.net, self.form, self.batch, self.steps = net.eval(), form, batch, net.steps
        n = net.steps
        with torch.no_grad():
            table = math.sqrt(net.width) * net.embed.weight.detach()
            k, v = net.read_text.keys(net.norm_c(table[net.start][None, None]))
            asked = net.queries.detach().clone()
            if batch is not None:
                k, v = k.expand(batch, -1, -1, -1), v.expand(batch, -1, -1, -1)
                asked = asked.repeat(batch, 1, 1)
            itself = CLOSED * torch.diag(torch.ones(n - 1), 1)
        for name, value in (
            ("table", table[: net.characters + 1].clone()),
            ("start_k", k.detach().clone()),
            ("start_v", v.detach().clone()),
            ("asked", asked),
            ("after", torch.triu(torch.ones(n - 1, n - 1))),
            ("itself", itself[None, None]),
            ("first", torch.zeros(batch or 1, 1, 1, 1)),
        ):
            self.register_buffer(name, value, persistent=False)

    @staticmethod
    def _chosen(logits: Tensor) -> Tensor:
        row = ((logits - logits.amax(-1, keepdim=True)) * 1000.0 + 1.0).clamp(0.0, 1.0)
        return row / row.sum(-1, keepdim=True)

    def _keys(self, chosen: Tensor, i: int, j: int) -> tuple[Tensor, Tensor]:
        net = self.net
        x = chosen @ self.table + self.asked[:, i:j]
        return net.read_text.keys(net.norm_c(x))

    def _again(
        self,
        logits: Tensor,
        start: tuple[Tensor, Tensor],
        asked: Tensor,
        first: Tensor,
        picture: tuple[Tensor, Tensor],
    ) -> Tensor:
        n = self.steps
        chosen = self._chosen(logits[:, : n - 1])
        k, v = self._keys(chosen, 0, n - 1)
        ended = (chosen[:, :, 0:1].transpose(1, 2) @ self.after).clamp(0.0, 1.0) * CLOSED
        bias = self.itself + torch.cat([first, ended.unsqueeze(1)], 3)
        text = torch.cat([start[0], k], 2), torch.cat([start[1], v], 2)
        return self.net.ask(asked, text, picture, bias)

    def forward(self, images: Tensor) -> Tensor:
        net, n = self.net, self.steps
        picture = net.look(images)
        k, v, asked, first = self.start_k, self.start_v, self.asked, self.first
        if self.batch is None:
            # as many rows as there are pictures, told by the pictures themselves: a shape read at run time is an integer
            none = picture[0][:, :1, :1, :1] * 0.0
            k, v, asked, first = k + none, v + none, asked + none[:, 0], first + none
        start = (k, v)
        if self.form == "single":
            logits = net.ask(asked, start, picture)
            logits = self._again(logits, start, asked, first, picture)
        else:
            rows: list[Tensor] = []
            for i in range(n):
                rows.append(net.ask(asked[:, i : i + 1], (k, v), picture))
                if i + 1 < n:
                    nk, nv = self._keys(self._chosen(rows[-1]), i, i + 1)
                    k, v = torch.cat([k, nk], 2), torch.cat([v, nv], 2)
            logits = torch.cat(rows, 1)
        return self._again(logits, start, asked, first, picture)
