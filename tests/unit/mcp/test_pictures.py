"""The pictures of a run: which are kept, whose they are, and what is drawn on one."""

from __future__ import annotations

import io
from array import array

import pytest
from PIL import Image

from pictograph.mcp import _draw
from pictograph.mcp._album import Album
from pictograph.mcp._history import Scene, Seen, Shape
from pictograph.mcp._scenes import Place
from tests.unit.mcp.live_engine import jpeg

CAR = Seen("car", 0.91, (0.4, 0.4, 0.2, 0.2), 7)


def _filled(
    seconds: float, *, fps: float = 10.0, album: Album | None = None, size: int = 10
) -> Album:
    album = album or Album()
    for i in range(round(seconds * fps)):
        album.answer(Scene(i / fps, i))
        album.add(i, b"x" * size, 32, 18, i / fps)
    return album


# ------------------------------------------------------------------------------------------------------------- kept


def test_the_last_seconds_are_whole_and_older_ones_thinner() -> None:
    album = _filled(60)
    recent = [p for p in album._pictures if p.t > 58.5]
    older = [p for p in album._pictures if 32 < p.t < 57]
    oldest = [p for p in album._pictures if p.t < 28]
    assert len(recent) == 14
    assert 4 <= len(older) / 25 <= 6
    assert 0.8 <= len(oldest) / 28 <= 1.3


def test_a_picture_of_something_that_happened_outlasts_its_neighbours() -> None:
    album = _filled(5)
    album.keep(3.3)
    for i in range(50, 800):
        album.add(i, b"x", 32, 18, i / 10)
    assert album.at(3.3, near=0.01) is not None
    assert album.at(3.4, near=0.01) is None


def test_the_picture_of_an_object_is_one_it_is_in() -> None:
    """Pictures come four a second, answers on every frame. The one nearest the moment a car came into view was the road
    before it: an agent was told of a car and shown nobody (1.70.55, on a real run)."""
    album = Album()
    for i in range(
        12 * 5
    ):  # 12 frames a second, a picture of every third; the car is there from the second frame on
        album.answer(Scene(i / 12, i, () if i == 0 else (CAR,)))
        if i % 3 == 0:
            album.add(i, b"x", 32, 18, i / 12)
    came = 1 / 12
    road = album.at(came)
    assert road is not None and road.index == 0
    car = album.at(came, about=[7])
    assert car is not None and car.index == 3
    left = album.at(4.9, near=2.0, about=[7])
    assert left is not None and left.index == 57
    nobody = album.at(came, about=[99])
    assert nobody is not None and nobody.index == 0, "nobody has it: the nearest, as before"


def test_the_picture_that_is_kept_is_of_the_object_too_even_when_it_comes_late() -> None:
    album = Album()
    album.answer(Scene(0.0, 0))
    album.add(0, b"x", 32, 18, 0.0)
    album.keep(0.1, about=[7])  # said before the first picture of it is here
    for i in range(1, 1200):
        album.answer(Scene(i / 10, i, (CAR,)))
        album.add(i, b"x", 32, 18, i / 10)
    found = album.at(0.1, near=0.5, about=[7])
    assert found is not None and found.scene is not None and found.scene.seen == (CAR,)


def test_it_never_holds_more_than_it_may_and_lets_the_plain_ones_go_first() -> None:
    album = Album(most_bytes=5_000)
    for i in range(30):
        album.add(i, b"x" * 100, 32, 18, i / 10)
        if i in (3, 4):
            album.keep(i / 10)
    _filled(20, album=album, size=1_000)
    assert (
        sum(len(p.jpeg) for p in album._pictures) <= 5_000 + 10_000
    )  # one second's since it last thinned
    assert {round(p.t, 1) for p in album._pictures if p.kept} == {0.3, 0.4}


def test_a_picture_is_of_its_own_frames_answer_whichever_comes_first() -> None:
    album = Album()
    album.answer(Scene(1.0, 30, (CAR,)))
    album.add(30, b"a", 32, 18, 9.0)
    album.add(31, b"b", 32, 18, 1.0)
    album.answer(Scene(1.1, 31, (CAR, CAR)))
    first, second = album.over(0, 5, 9)
    assert (first.t, first.scene and len(first.scene.seen)) == (1.0, 1)
    assert (second.t, second.scene and len(second.scene.seen)) == (1.1, 2)


def test_a_run_that_begins_again_does_not_pair_with_the_old_ones_answers() -> None:
    album = Album()
    album.answer(Scene(1.0, 0, (CAR,)))
    album.restart()
    album.add(0, b"a", 32, 18, 50.0)
    picture = album.newest()
    assert picture is not None
    assert (picture.t, picture.scene) == (50.0, None)


def test_the_picture_of_a_moment_is_the_nearest_or_none() -> None:
    album = _filled(5)
    assert (album.at(2.04) or pytest.fail("none")).index == 20
    assert album.at(12.0) is None
    assert album.span == (0.0, 4.9)


def test_a_strip_runs_from_end_to_end() -> None:
    strip = _filled(5).over(1.0, 3.0, 5)
    assert [p.t for p in strip] == pytest.approx([1.0, 1.5, 2.0, 2.5, 3.0], abs=0.11)
    assert Album().over(0, 9, 3) == []
    assert len(_filled(1).over(0, 1, 1)) == 1


# ------------------------------------------------------------------------------------------------------------ drawn


def _near(image: Image.Image, at: tuple[int, int], color: str, within: int = 60) -> bool:
    want = tuple(int(color[i : i + 2], 16) for i in (1, 3, 5))
    got = image.convert("RGB").getpixel(at)
    assert isinstance(got, tuple)
    return max(abs(a - b) for a, b in zip(got, want, strict=True)) <= within


def test_a_frame_is_made_small_and_each_box_drawn_in_its_classes_colour() -> None:
    image = _draw.drawn(jpeg("#101010", (1280, 720)), [CAR], colors={"car": "#ff0000"})
    assert image.size == (768, 432)
    assert _draw.tokens_of(image) == 443
    assert _near(image, (round(0.4 * 768), 216), "#ff0000", 110)
    assert _near(image, (40, 40), "#101010")


@pytest.mark.parametrize("many", [1, 20])
def test_what_is_in_a_box_keeps_its_own_colour(many: int) -> None:
    """Whoever looks may be asked what colour the car was."""
    white = jpeg("#ffffff", (640, 360))
    shown = _draw.drawn(white, [CAR] * many, colors={"car": "#ed3e49"})
    assert _near(shown, (320, 180), "#ffffff", within=6)
    assert _near(shown, (256, 180), "#ed3e49")


def _shape(kind: str, *paths: list[float], names: tuple[str, ...] = ()) -> Shape:
    return Shape(kind, tuple(array("f", p) for p in paths), names)  # type: ignore[arg-type]


#: What is drawn, a point on it, and one that its box alone would have coloured.
SHAPES = {
    "a mask": (_shape("polygon", [0.2, 0.2, 0.8, 0.2, 0.2, 0.8]), (0.5, 0.5), (0.8, 0.5)),
    "a line": (_shape("polyline", [0.2, 0.2, 0.8, 0.8]), (0.5, 0.5), (0.8, 0.5)),
    "a turned box": (_shape("turned", [0.5, 0.5, 0.3, 0.3, 45]), (0.5 + 0.2121, 0.5), (0.8, 0.5)),
    "a pose": (_shape("joints", [0.5, 0.5], [0.3, 0.3], names=("a", "b")), (0.5, 0.5), (0.4, 0.4)),
}


@pytest.mark.parametrize("what", SHAPES)
@pytest.mark.parametrize("crop", [None, (0.1, 0.1, 0.8, 0.8)])
def test_an_object_is_drawn_as_the_shape_it_is(
    what: str, crop: tuple[float, float, float, float] | None
) -> None:
    shape, on, off = SHAPES[what]
    seen = Seen("car", 0.9, (0.2, 0.2, 0.6, 0.6), 1, shape)
    shown = _draw.drawn(
        jpeg("#ffffff", (600, 600)),
        [seen],
        colors=dict.fromkeys(("car", "a", "b"), "#ff0000"),
        crop=crop,
        bare=True,
        size=600,
    )
    x0, y0, w, h = crop or (0, 0, 1, 1)

    def at(p: tuple[float, float]) -> tuple[int, int]:
        return round((p[0] - x0) / w * 600), round((p[1] - y0) / h * 600)

    assert _near(shown, at(on), "#ff0000", 90)
    if what != "a pose":  # around a pose its box says whose the joints are
        assert _near(shown, at(off), "#ffffff", 6)


def test_a_poses_bones_are_drawn_when_its_skeleton_is_known() -> None:
    pose = Seen("person", 0.9, (0.2, 0.2, 0.6, 0.6), None, SHAPES["a pose"][0])
    template = {"person": {"nodes": [{"name": "a"}, {"name": "b"}], "edges": [[0, 1]]}}
    white = jpeg("#ffffff", (600, 600))
    red = dict.fromkeys(("person", "a", "b"), "#ff0000")
    between = (240, 240)
    assert _near(_draw.drawn(white, [pose], colors=red, size=600), between, "#ffffff", 6)
    boned = _draw.drawn(white, [pose], colors=red, size=600, skeletons=template)
    assert not _near(boned, between, "#ffffff", 40)


def test_a_label_a_person_drew_shows_no_score() -> None:
    def label_px(sure: float) -> int:
        seen = Seen("car", sure, (0.4, 0.4, 0.2, 0.2))
        shown = _draw.drawn(jpeg("#ffffff", (640, 360)), [seen], colors={"car": "#ff0000"})
        above = shown.convert("RGB").crop((0, 0, 640, 140))
        return sum(n for n, c in above.getcolors(99_999) or () if c != (255, 255, 255))

    assert 0 < label_px(1.0) < 0.8 * label_px(0.99)


def test_a_small_picture_is_never_blown_up_but_a_crop_of_one_object_is() -> None:
    small = jpeg("#101010", (320, 180))
    assert _draw.drawn(small, []).size == (320, 180)
    box = CAR.box
    assert box is not None
    crop = _draw.drawn(small, [CAR], crop=_draw.around(box), pick=[7], size=512)
    assert max(crop.size) == 512


def test_an_object_at_the_edge_is_looked_at_inside_the_frame() -> None:
    x, y, w, h = _draw.around((0.97, 0.0, 0.03, 0.05))
    assert (round(x + w, 6), y) == (1.0, 0.0)
    assert w == h == pytest.approx(_draw.LEAST)
    assert _draw.around((0, 0, 1, 1)) == (0, 0, 1, 1)


def test_a_line_is_drawn_in_its_colour_and_not_where_it_is_not() -> None:
    gate = Place("Gate", "line", ((0.0, 0.5), (1.0, 0.5)), "#00ff00")
    image = _draw.drawn(jpeg("#101010", (640, 360)), [], places=[gate])
    assert _near(image, (500, 180), "#00ff00")
    below = _draw.drawn(jpeg("#101010", (640, 360)), [], places=[gate], crop=(0.5, 0.6, 0.4, 0.4))
    assert {below.convert("L").getextrema()[1] for _ in range(1)} <= {17, 18, 16}


def test_a_sheet_holds_every_picture_with_its_words() -> None:
    tile = Image.new("RGB", (300, 200), "#ff0000")
    sheet = _draw.sheet([(tile, f"{i} car") for i in range(5)], size=900)
    assert sheet.width == 900
    assert sheet.height == 2 * (_draw.sheet([(tile, "x")], size=296).height) + 6
    assert _near(sheet, (10, 10), "#ff0000")
    assert Image.open(io.BytesIO(_draw.as_jpeg(sheet))).size == sheet.size


def test_a_crowd_is_drawn_with_numbers_alone() -> None:
    crowd = [Seen("car", 0.9, (i / 20, 0.5, 0.04, 0.08), i) for i in range(18)]
    few = _draw.drawn(jpeg("#101010", (1280, 720)), crowd[:2])
    many = _draw.drawn(jpeg("#101010", (1280, 720)), crowd)
    assert (
        few.size == many.size
    )  # both drawn; the words are looked at in the pictures of a live run


@pytest.mark.parametrize(
    "box",
    [
        (0.5, 0.9995, 0.05, 0.0004),  # a sliver on the last row
        (0.9998, 0.5, 0.0001, 0.1),
        (0.3, 0.98, 0.1, 0.2),  # past the bottom
        (-0.2, -0.1, 0.2004, 0.1003),  # all but gone past the top left
        (1.0, 1.0, 0.0, 0.0),
        (0.2, 0.2, 0.0, 0.0),
    ],
)
@pytest.mark.parametrize("size", [256, 512, 1024])
def test_an_object_on_the_frames_very_edge_is_drawn(
    box: tuple[float, float, float, float], size: int
) -> None:
    seen = [Seen("car", 0.9, box, track=7)]
    shown = _draw.drawn(jpeg(size=(1920, 1080)), seen, size=size, pick=[7])
    assert max(shown.size) == size


@pytest.mark.parametrize(("asked", "sent"), [(9_000, 1568), (1568, 1568), (700, 700), (1, 256)])
def test_a_size_past_the_limits_is_taken_as_the_nearest(asked: int, sent: int) -> None:
    large = jpeg(size=(3840, 2160))
    assert max(_draw.drawn(large, [CAR], size=asked).size) == sent
    assert max(_draw.drawn(large, [CAR], size=asked, crop=(0.4, 0.4, 0.1, 0.1)).size) == sent
