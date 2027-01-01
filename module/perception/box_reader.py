"""BOX perception only. Reference coordinates: 1280x720 navigation, 960x540 details, 2560x1440 cards."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from module.box_sync import Reading
from module.navigation.page_graph import classify_page
from module.perception.box_border import BorderReader

COLS = (302, 440, 577, 715, 852, 989)
ROWS = (113, 305, 497)
EGO_COLS = (270, 432, 594, 756, 918)
# Only stable interface controls and sinner emblems, no account banner or team portraits.
REGIONS = {
    "home": (785, 615, 864, 674),
    "sinners": (864, 615, 940, 674),
    "all": (1167, 150, 1235, 284),
    "tabs": (388, 34, 687, 83),
    "owned": (1088, 44, 1210, 76),
    "ego": (388, 34, 687, 83),
    "detail": (657, 241, 1128, 292),
    "back": (48, 21, 127, 74),
}


def resize(img: np.ndarray, size: tuple[int, int] = (1280, 720)) -> np.ndarray:
    if abs(img.shape[1] / img.shape[0] - 16 / 9) > 0.01:
        raise ValueError("BOX 仅支持完整 16:9 游戏窗口")
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def crop(img: np.ndarray, key: str) -> np.ndarray:
    x, y, x2, y2 = REGIONS[key]
    return img[y:y2, x:x2, 1]


def calibrate(
    folder: Path, home: np.ndarray, grid: np.ndarray, identities: np.ndarray, egos: np.ndarray, detail: np.ndarray
) -> None:
    """Prepare a local reference from an ordered all-identities list and four known views."""
    lobby, team, ref, ego, overview = map(resize, (home, grid, identities, egos, detail))
    images = dict(home=lobby, sinners=team, all=team, tabs=ref, owned=ref, ego=ego, detail=overview, back=overview)
    icons = np.stack([ref[y - 15 : y + 15, x - 15 : x + 15] for y in ROWS[:2] for x in COLS])
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "controls.npz", icons=icons, **{k: crop(v, k) for k, v in images.items()})


def spans(mask: np.ndarray) -> list[tuple[int, int]]:
    return [(int(a), int(b)) for a, b in np.flatnonzero(np.diff(np.r_[0, mask, 0])).reshape((-1, 2))]


def marker(img: np.ndarray) -> int | None:
    # 同步按钮左侧才是人格阶级。排除标题后缀、升级按钮、下方 E.G.O 阶级。
    bar = img[137:166, 757:800]
    m = (bar[:, :, 2] > 185) & (bar[:, :, 1] > 105)
    top, low = [spans(m[k : k + 3].sum(0) > 1) for k in (3, 22)]
    top = [x for x in top if x[0] > 1]
    low = [x for x in low if x[0] > 1]

    def aligned(row: list[tuple[int, int]], expected: list[float]) -> bool:
        return len(row) == len(expected) and all(
            abs((a + b) / 2 - target) <= 2 and 2 <= b - a <= 7 for (a, b), target in zip(row, expected)
        )

    if (
        aligned(top, [8, 16, 32])
        and len(low) == 2
        and aligned(low[:1], [8])
        and 18 <= low[1][0] <= 23
        and 26 <= low[1][1] <= 31
    ):
        return 4
    for stage, centers in [(1, [35]), (2, [25.5, 34.5]), (3, [14.5, 23.5, 32.5])]:
        if aligned(top, centers) and aligned(low, centers):
            return stage
    return None


def clean(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", s).lower() if c.isalnum())


def title_match(title: str, candidates: dict[str, str]) -> str | None:
    # 对同一罪人按本地中文名称消歧。异文协会名称仅在后半段唯一时保留为候选。
    word = clean(title)
    if not word:
        return None
    found = []
    by_branch = []
    for key, full in candidates.items():
        canonical = clean(full.rsplit(" ", 1)[0])
        same = word == canonical
        if canonical.endswith("iiii") and len(canonical) > 8:
            # OCR may fuse three of the four title strokes into 川. The
            # progression rank is read separately from the gold button glyph.
            same |= re.fullmatch(re.escape(canonical[:-4]) + r"(?:[il1]{1,4}|川[il1]?|训)?", word) is not None
        if "协会" in word and "协会" in canonical:
            suffix = word.split("协会", 1)[1]
            if len(suffix) >= 4 and suffix == canonical.split("协会", 1)[1]:
                by_branch.append(key)
        if same:
            found.append(key)
    if not found:
        found = by_branch
    return found[0] if len(found) == 1 else None


def ego_match(title: str, pool: dict[str, str]) -> str | None:
    word = clean(title)
    if len(word) < 2:
        return None
    matches = [k for k, v in pool.items() if clean(v) == word or (len(word) >= 5 and clean(v).startswith(word))]
    return matches[0] if len(matches) == 1 else None


def ego_rank(glyph: np.ndarray) -> int | None:
    # The card edge is slanted. Ignore the left frame and check both ends of the strokes.
    if glyph.shape != (54, 44):
        return None

    def strokes(y: int) -> list[float]:
        runs = spans((glyph[y : y + 4] > 138).sum(axis=0) >= 3)
        return [(a + b) / 2 for a, b in runs if a >= 4 and 2 <= b - a <= 10]

    top, low = strokes(17), strokes(32)

    def near(read: list[float], want: list[int]) -> bool:
        return len(read) == len(want) and all(abs(i - j) <= 3 for i, j in zip(read, want))

    if near(top, [11, 21, 35]) and (near(low, [11, 27]) or near(low, [11, 25, 30])):
        return 4
    for rank, centers in [(1, [23]), (2, [17, 28]), (3, [12, 23, 34])]:
        if near(top, centers) and near(low, centers):
            return rank
    return None


def corr(img: np.ndarray, tpl: np.ndarray) -> float:
    return float(cv2.matchTemplate(img, tpl, cv2.TM_CCOEFF_NORMED).max())


class Reader:
    def __init__(self, folder: Path, names: dict[str, str], ocr: Any):
        self.names = names
        self.ocr = ocr
        self.borders = BorderReader.load(folder)
        with np.load(folder / "controls.npz", allow_pickle=False) as data:
            self.controls = dict(data)
        self.icons = self.controls.pop("icons")
        self.small = [cv2.cvtColor(t, cv2.COLOR_BGR2GRAY)[2:-2, 2:-2] for t in self.icons]
        self.templates = []
        for length in (33, 35, 37, 39):
            vec = (np.arange(length) - (length - 1) / 2) ** 2
            mask = (vec[None, :] + vec[:, None] < (0.46 * length) ** 2).astype("uint8")
            self.templates.append((mask, [cv2.resize(t, (length, length)) for t in self.icons]))

    @staticmethod
    def save_diagnostic(frame: np.ndarray, path: Path) -> None:
        img = resize(frame)
        img[:165, :660] = 0
        img[580:, :720] = 0
        cv2.imwrite(str(path), img)

    def read(self, im: np.ndarray, x: float = 1, y: float = 1, min_score: float = 0.80) -> str:
        if im.size == 0:
            return ""
        r = self.ocr(cv2.resize(im, None, fx=x, fy=y, interpolation=cv2.INTER_CUBIC), use_det=False, use_cls=False)
        return r.txts[0].strip() if r.txts and r.scores[0] >= min_score else ""

    def page(self, frame: np.ndarray) -> str:
        img = resize(frame)

        def match(key: str) -> bool:
            piece = crop(img, key)
            template = self.controls[key]
            x, y, x2, y2 = REGIONS[key]
            return corr(img[y - 6 : y2 + 6, x - 6 : x2 + 6, 1], template) > 0.78 and piece.std() > template.std() * 0.66

        if match("detail") and match("back"):
            return "identity_detail"
        if match("owned") and img[54:66, 1134:1149, 1].mean() >= 50 and img[54:66, 1188:1202, 1].mean() < 42:
            if match("tabs"):
                return "identity_list"
            if match("ego"):
                return "ego_list"
        if match("all") and match("sinners"):
            return "sinners"
        if match("home"):
            text = self.ocr(img, use_det=True, use_cls=False).txts
            values = list(text) if text is not None else []
            if (
                not any(t in "".join(values) for t in ("确认", "关闭", "今日不再显示", "领取", "公告"))
                and classify_page(values).name == "lobby"
            ):
                return "lobby"
        return "unknown"

    def selected_first(self, frame: np.ndarray) -> bool:
        """The first card must show the red SELECTED bar, not just a highlighted border."""
        img = resize(frame)
        strip = img[188:216, 196:306]
        red = (strip[:, :, 2] > 140) & (strip[:, :, 0] < 95)
        # Some historical captures are monochrome; require a legible, high-contrast label there too.
        gray = np.array_equal(strip[:, :, 0], strip[:, :, 2]) and strip.std() > 48
        return bool((red.mean() > 0.56 or gray) and clean(self.read(img[186:217, 189:316], 2, 3)) == "selected")

    @staticmethod
    def team_matches(before: np.ndarray, after: np.ndarray) -> bool:
        """Compare the 12 sidebar portraits, excluding borders, levels and rank glyphs."""
        a, b = (cv2.cvtColor(resize(f), cv2.COLOR_BGR2GRAY) for f in (before, after))
        for y in range(192, 498, 61):
            for x in (68, 136):
                left = a[y - 13 : y + 9, x - 17 : x + 17]
                right = b[y - 15 : y + 11, x - 19 : x + 19]
                if left.std() < 6 or corr(right, left) < 0.86:
                    return False
        return True

    def slots(self, frame: np.ndarray, role: int, ego: bool = False) -> int:
        img = cv2.cvtColor(resize(frame), cv2.COLOR_BGR2GRAY)
        if not 1 <= role <= 12:
            return 0
        seen = []
        for y in (112, 304, 496) if ego else ROWS:
            for x in EGO_COLS if ego else COLS:
                roi = img[y - 21 : y + 21, x - 21 : x + 21]
                score = corr(roi, self.small[role - 1])
                if score > 0.67:
                    seen.append(True)
                elif score > 0.59 or any(corr(roi, icon) > 0.68 for icon in self.small):
                    return 0
                else:
                    seen.append(False)
        n = sum(seen)
        if not all(seen[:n]) or n == len(seen):
            return 0
        return n

    def egos(self, frame: np.ndarray, role: int, count: int) -> list[Reading | None]:
        pool = {k: v for k, v in self.names.items() if k.startswith(f"2{role:02d}") and len(k) == 5}
        large = resize(frame, (2560, 1440))
        results = []
        for slot in range(count):
            x = 539 + 324 * (slot % 5)
            y = 384 * (slot // 5)
            band = large[y + 492 : y + 546, x + 82 : x + 126]
            # The red glow connects III into one block on live colour frames.
            # Green isolates the gold cores and also works on grayscale captures.
            rank = ego_rank(band[:, :, 1])
            item = None
            if rank:
                for top, bottom in [(505, 549), (491, 561), (499, 554)]:
                    text = self.read(large[y + top : y + bottom, x - 78 : x + 78], min_score=0.78)
                    item = ego_match(text, pool)
                    if item:
                        break
                if not item:
                    text = self.read(large[y + 505 : y + 550, x - 64 : x + 64], 1.3, 1, min_score=0.76)
                    item = ego_match(text, pool)
                if not item:
                    item = ego_match(self.read(large[y + 505 : y + 550, x - 47 : x + 47], 1.3, 1), pool)
            results.append(Reading(item, None, rank) if item and rank else None)
        return results

    def _card_level(self, frame: np.ndarray, index: int) -> tuple[int, int] | None:
        # The number of wrapped title lines changes the vertical location of LV.
        x = 567 + 275 * (index % 6)
        for width, scale in ((41, 1), (39, 1.5)):
            for center in (456, 424, 488, 392):
                y = center + 384 * (index // 6)
                s = self.read(frame[y - 18 : y + 18, x - width : x + width + 1], scale, min_score=0.78)
                hit = re.fullmatch(r"lv([0-9]{2})", clean(s))
                if hit and int(hit[1]):
                    return int(hit[1]), y
        return None

    def card_level(self, frame: np.ndarray, index: int) -> int | None:
        result = self._card_level(frame, index)
        return result[0] if result else None

    def list_card(self, frame: np.ndarray, index: int, role: int, cached: str | None) -> Reading | None:
        """Read the visible owned card. A cached portrait can replace only the title."""
        rank = self.borders.rank(frame, index) if self.borders else None
        if not rank:
            return None
        result = self._card_level(frame, index)
        if not result:
            return None
        level, y = result
        if cached:
            return Reading(cached, level, rank)
        x = 610 + 275 * (index % 6)
        pool = {k: v for k, v in self.names.items() if k.startswith(f"1{role:02d}")}
        bottom = 520 + 384 * (index // 6)
        for width in (213, 105):
            lines = [
                self.read(frame[cy - 13 : cy + 22, x - width : x], min_score=0.80)
                for cy in range(y + 32, bottom + 1, 32)
            ]
            if all(lines):
                key = title_match("".join(lines), pool)
                if key:
                    return Reading(key, level, rank)
        return None

    def emblem(self, img: np.ndarray) -> tuple[int, int] | None:
        area = img[79:127, 492:868]
        ranking = []
        for i in range(12):

            def score(mask: np.ndarray, icons: list[np.ndarray]) -> tuple[float, int]:
                a = cv2.matchTemplate(area, icons[i], cv2.TM_CCOEFF_NORMED, mask=mask)
                a[~np.isfinite(a)] = -1
                _, v, _, pt = cv2.minMaxLoc(a)
                return v, pt[0] + 492 + mask.shape[1] // 2

            best, x = max(score(m, t) for m, t in self.templates)
            ranking.append((best, i + 1, x))
        first, second = sorted(ranking, reverse=True)[:2]
        if first[0] < 0.77 or first[0] - second[0] < 0.15:
            return None
        return first[1], first[2]

    def level(self, img: np.ndarray) -> int | None:
        band = img[130:158, 525:622, 1]
        stats = cv2.connectedComponentsWithStats((band > 138).astype("uint8"))[2][1:]
        digits = sorted(
            (int(x) + 525, int(x + w) + 525) for x, y, w, h, area in stats if 19 <= h <= 24 and 2 <= w <= 14
        )
        if not 1 <= len(digits) <= 3 or any(b[0] - a[1] > 6 for a, b in zip(digits, digits[1:])):
            return None
        box = img[130:159, digits[0][0] - 3 : digits[-1][1] + 3]
        a, b = self.read(box, 2.5, 1.8), self.read(box, 3.9, 2.1)
        if a == b and re.fullmatch(r"[0-9]{1,3}", a) and len(a) == len(digits) and 1 <= int(a) <= 100:
            return int(a)
        return None

    def detail_title(self, title: np.ndarray, native: np.ndarray, pool: dict[str, str]) -> str | None:
        # Keep fine strokes (未 / 末) at native resolution. The blue channel
        # separates pale lettering from the yellow nameplate.
        blue = native[:, :, 0]
        crops = ((title, 2, 2), (title, 3, 2), (native, 1.5, 1), (blue, 1, 1), (blue, 1.5, 1))
        match = None
        for image, sx, sy in crops:
            item = title_match(self.read(image, sx, sy), pool)
            if item:
                if match:
                    return item if match == item else None
                match = item
        return None

    def detail(self, frame: np.ndarray) -> Reading | None:
        img = resize(frame, (960, 540))
        up = marker(img)
        if not up:
            return None
        who = self.emblem(img)
        if who is None:
            return None
        sinner, x = who
        title = img[87:121, x + 26 : 897]
        sx, sy = frame.shape[1] / 960, frame.shape[0] / 540
        native = frame[round(87 * sy) : round(121 * sy), round((x + 26) * sx) : round(897 * sx)]
        pool = {k: v for k, v in self.names.items() if k.startswith(f"1{sinner:02d}")}
        item = self.detail_title(title, native, pool)
        if not item:
            return None
        level = self.level(img)
        if level is None or ((self.read(img[140:163, 819:874], 3, 2) == "MAX") != (up == 4)):
            return None
        return Reading(item, level, up)


def face(image: np.ndarray, index: int) -> np.ndarray:
    """Small normalized art and label sample. Matching the card never creates a new receipt."""
    x = 382 + 275 * (index % 6)
    y = 219 + 384 * (index // 6)
    art = image[y + 32 : y + 316, x + 20 : x + 214]
    gray = cv2.cvtColor(art, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (32, 40), interpolation=cv2.INTER_AREA)


def same_face(left: np.ndarray, right: np.ndarray) -> bool:
    return left.shape == right.shape and cv2.absdiff(left, right).mean() < 4 and corr(left, right) > 0.985


def live_reader(store: Any) -> Reader:
    """Refresh name candidates from the installed translation without rebuilding the shared DB."""
    import sqlite3

    from rapidocr import RapidOCR

    from module.expert.game_kb import _clean_text, _iter_data_list, resolve_lang_dir

    names = {}
    if store.game_kb.is_file():
        conn = sqlite3.connect(store.game_kb.as_uri() + "?mode=ro", uri=True)
        try:
            names.update(conn.execute("SELECT id,name FROM records WHERE kind IN ('identity','ego') AND length(id)=5"))
        finally:
            conn.close()
    lang = resolve_lang_dir()
    for mask in ("Personalities*.json", "Egos*.json"):
        for file in sorted(lang.glob(mask)):
            for entry in _iter_data_list(file):
                key = str(entry.get("id", ""))
                if len(key) != 5 or not key.isdigit():
                    continue
                name = _clean_text(entry.get("name"))
                title = _clean_text(entry.get("title")).replace("\n", " ") if mask.startswith("P") else ""
                if name:
                    names[key] = f"{title} {name}".strip()
    cv2.setNumThreads(1)
    ocr = RapidOCR(
        params={
            "Global.log_level": "error",
            "EngineConfig.onnxruntime.intra_op_num_threads": 1,
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
            "Det.limit_side_len": 512,
        }
    )
    return Reader(store.box_evidence, names, ocr)
