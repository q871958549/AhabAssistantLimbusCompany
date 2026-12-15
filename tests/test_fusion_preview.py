"""Checks for the short, anchored row above owned gifts in the dual-team shop."""
import cv2
import numpy as np
import pytest
from PIL import Image

from tasks.mirror import fusion_preview as fp

LABELS = [(1269, 462), (1269, 731), (2234, 477), (169, 232), (794, 214)]
ICON = fp.RecipeIcon("orbit", 1356)


def _panel():
    a = np.zeros((1440, 2560), np.uint8)
    a[983:1038, 521:576] = 160
    a[988:1033, 526:571] = 23
    art = np.random.default_rng(47).integers(0, 150, (160, 160), dtype=np.uint8)
    a[510:670, 1276:1436] = art
    return a, art


@pytest.mark.parametrize("case", [
    "pair", "inventory", "wrong_row", "wrong_size", "changed", "no_checkbox", "marked", "filled",
    "scrolled", "same", "twice", "corner_match", "only_badge",
    "glyph_edges", "label_change", "label_fade", "gap", "tiny_art_change",
])
def test_must_have_two_idle_frames_with_anchored_top_row(monkeypatch, case):
    a, art = _panel()
    assert fp._shape(art) is None
    if case != "only_badge":
        monkeypatch.setattr(fp, "_shape", lambda c: "orbit" if np.array_equal(c, art) else None)
    labels = list(LABELS)
    if case == "inventory":
        a[790:950, 1276:1436] = art
        a[510:670] = 0
    elif case == "wrong_row":
        labels[1] = (120, 731)
    elif case == "corner_match":
        labels = labels[2:]
    elif case == "no_checkbox":
        a[983:1038, 521:576] = 0
    elif case == "marked":
        a[1005:1010, 544:552] = 200
    elif case == "filled":
        a[498:561, 443:501] = 80
    elif case == "scrolled":
        a[510:670] = 0
        a[638:798, 1276:1436] = art
    elif case == "twice":
        a[510:670, 1468:1628] = art
    first = Image.fromarray(a.copy())
    if case == "changed":
        a[512:614, 1430:1450] = 230
    elif case == "glyph_edges":
        a[455, 1292:1306] = 1
        a[721:724, 1324:1371] = 2
    elif case == "label_change":
        a[455, 1292] = 3
    elif case == "label_fade":
        a[730:733, 1300:1367] = 1
    elif case == "gap":
        a[496, 1321] = 1
    elif case == "tiny_art_change":
        a[590, 1551] = 1
    second = first if case == "same" else Image.fromarray(a)
    if case == "wrong_size":
        second = second.resize((1280, 720))
    assert fp.available_icons(first, second, labels) == ([ICON] if case in ("pair", "glyph_edges") else [])


@pytest.mark.parametrize("case", ["match", "unrelated", "empty", "missing", "paid", "two", "four", "shifted"])
def test_preview_matches_only_the_original_shape_and_three_inputs(monkeypatch, case):
    a, art = _panel()
    monkeypatch.setattr(fp, "_shape", lambda c: "orbit" if np.array_equal(c, art) else None)
    preview = a.copy()
    for x, y in fp._SLOTS[:{"two": 2, "four": 4}.get(case, 3)]:
        preview[y-43:y+43, x-43:x+43] = art[:86, :86]
    if case == "paid":
        preview[1001:1018, 541:558] = 185
    if case == "unrelated":
        art = np.fliplr(art)
    if case != "empty":
        x = 680 if case == "shifted" else 631
        preview[600:804, x:x+204] = cv2.resize(art, (204, 204))
    frame = None if case == "missing" else Image.fromarray(preview)
    assert fp.matches_preview(Image.fromarray(a), frame, ICON) is (case == "match")


@pytest.mark.parametrize("case", [
    "ok", "wrong_shape", "different_material", "swapped", "different_result", "extra", "paid", "masked",
])
def test_material_confirmation_reuses_three_images_and_a_single_output(monkeypatch, case):
    a, art = _panel()
    target = np.zeros_like(a)
    rng = np.random.default_rng(19)
    inner = fp._art_hash(art[25:122, 24:133])
    monkeypatch.setattr(fp, "_SHAPES", {"orbit": (0, inner)})
    a[600:804, 631:835] = cv2.resize(art, (204, 204))
    for (x, y), dst in zip(reversed(fp._SLOTS[2:]), [400, 658, 914], strict=True):
        image = rng.integers(0, 200, (180, 180), dtype=np.uint8)
        a[y-90:y+90, x-90:x+90] = image
        target[521:719, dst-99:dst+99] = cv2.resize(image, (198, 198))
    target[486:828, 1818:2160] = cv2.resize(a[585:819, 616:850], (342, 342))
    if case == "different_material":
        target[521:719, 559:757] = 42
    if case == "swapped":
        target[521:719, 559:757] = target[521:719, 301:499]
    if case == "different_result":
        target[486:828, 1818:2160] = 72
    if case == "extra":
        target[615:628, 1150:1180] = 80
    if case == "paid":
        a[1001:1018, 541:558] = 180
    if case == "masked":
        a[510:670, 1276:1436] = 0
    shape = "hourglass" if case == "wrong_shape" else "orbit"
    assert fp.matches_confirmation(Image.fromarray(a), Image.fromarray(target), shape) is (case == "ok")


@pytest.mark.parametrize("has_first,has_fifth,seen,attempted,expected", [
    (True, True, [], set(), "hourglass"),
    (False, True, [], set(), "orbit"),
    (True, False, [], set(), "hourglass"),
    (False, False, [], set(), None),
    (True, True, ["第一类永动机++"], set(), "orbit"),
    (True, True, ["第五类永动机"], set(), "hourglass"),
    (True, True, ["第一类永动机", "第五类永动机"], set(), None),
    (True, True, [], {"hourglass"}, "orbit"),
    (True, False, [], {"hourglass"}, None),
    (True, True, [], {"hourglass", "orbit"}, None),
])
def test_charge_recipe_binds_each_machine_to_its_own_history(has_first, has_fifth, seen, attempted, expected):
    materials = ["护腕+", "1B型八角螺栓", "物理屏蔽力场"] if has_first else []
    if has_fifth:
        materials += ["简历++", "避雷针", "不间断电源装置", "微型电线杆"]
    observed = materials + seen
    shapes = fp.eligible_charge_shapes(observed)
    assert next((s for s in shapes if s not in attempted), None) == expected
    assert observed == materials + seen
