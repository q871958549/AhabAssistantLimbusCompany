"""Idle question and post-roll transitions must stay on verified event pages."""
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from tasks.event.event_handling import EventHandling as Events


def _read(text):
    return SimpleNamespace(txts=(text,), scores=(.99,))


@pytest.mark.parametrize("fault", [
    "ok", "modal", "weak", "malformed", "moved", "icon", "different", "weak_pair", "unknown",
    "no_rec", "missing", "frozen", "reverse", "printed", "dim", "option", "margin", "strong_icon",
])
def test_three_affinity_speaker_requires_exact_rechecks_and_progress(monkeypatch, fault):
    from module.ocr import ocr

    title, trio = "让哪位罪人发言？", "怠情/暴食/傲慢有利"
    frame = np.zeros((1440, 2560), np.uint8)
    if fault != "dim":
        frame[338:378, 1532:2242] = 172
    if fault == "option":
        frame[600:900, 1460:2270] = 115
    if fault == "margin":
        frame[302:321, 35:58] = 165
    boxes = np.array([[[x, y], [u, y], [u, v], [x, v]] for x, y, u, v in (
        (194, 64, 329, 117), (324, 69, 731, 114), (278, 160, 565, 203),
    )], dtype=float)
    if fault == "moved":
        boxes[0] += 24
    if fault == "malformed":
        boxes[1, 0, 1] = np.nan
    stamp = {"frozen": "00:00:22:58", "reverse": "00:00:21:58", "missing": ""}.get(fault, "00:00:22:75")

    def read(image):
        width = image.shape[1]
        if width == 860:
            noise = {"modal": "确认", "icon": "沙"}.get(fault, "沙业")
            return SimpleNamespace(txts=[noise, "傲慢有利" if fault == "unknown" else trio, title],
                                   scores=[.97 if fault == "strong_icon" else .576, .93,
                                           .81 if fault == "weak" else .99], boxes=boxes)
        if width == 478 and fault == "weak_pair":
            return SimpleNamespace(txts=(trio,), scores=(.939,))
        return _read({88: "RE" if fault == "no_rec" else "REC", 271: stamp,
                      520: "让哪位罪人传话？" if fault == "printed" else title,
                      478: "傲慢有利" if fault == "different" else trio}.get(width, ""))

    monkeypatch.setattr(ocr, "run", read)
    current = Events.check_question(Image.fromarray(frame))
    if fault not in ("ok", "frozen", "reverse"):
        assert current is None
    else:
        assert current and current[:2] == (title, trio)
        assert Events.question_advanced((title, trio, 2258), current) is (fault == "ok")


@pytest.mark.parametrize("case", [
    "ok", "period", "wrong_header", "weak", "extra", "moved", "dim", "panel", "wrong_title", "wrong_sin",
    "no_rec", "partial", "different", "low_story", "modal", "no_time", "same", "reverse", "other_ending",
])
def test_kromer_intro_requires_a_complete_story_and_moving_recording(monkeypatch, case):
    from module.ocr import ocr

    title, sin = "谁能抓住这个破绽？", "暴怒有利"
    frame = np.zeros((1440, 2560), np.uint8)
    frame[338:378, 1532:2242] = 110 if case == "dim" else 180
    if case == "panel":
        frame[650:780, 1560:2050] = 120
    labels = ["傲慢有利" if case == "wrong_header" else sin, title]
    if case == "extra":
        labels.insert(0, "不明")
    boxes = np.array([[[378, 69], [560, 68], [560, 114], [378, 116]],
                      [[259, 163], [585, 162], [585, 201], [260, 201]]])
    lines = ["克罗默深深地喘着气。或许正是她成为那副姿态的代价", "她的姿势凌乱，眼神则不知凝视着何方。",
             "克罗默已经精神涣散，如今正是给她致命一击的时机。"]
    if case == "period":
        lines[0] += "。"
    if case == "partial":
        lines.pop()
    if case == "different":
        lines[1] = "其他故事。"
    if case == "modal":
        lines.append("确认")

    def read(area):
        width = area.shape[1]
        if width == 860:
            return SimpleNamespace(txts=labels, boxes=boxes+30 if case == "moved" else boxes,
                                   scores=[.93 if case == "weak" else .99]*len(labels))
        if width == 1184:
            return SimpleNamespace(txts=lines, scores=[.93 if case == "low_story" else .99]*len(lines))
        return _read({88: "RE" if case == "no_rec" else "REC", 250: "傲慢有利" if case == "wrong_sin" else sin,
                      550: "其他问题？" if case == "wrong_title" else title}[width])

    stamps = iter((2080, {"same": 2080, "reverse": 1970, "no_time": None}.get(case, 2340)))
    monkeypatch.setattr(ocr, "run", read)
    monkeypatch.setattr(Events, "intro_clock", staticmethod(lambda _: next(stamps)))
    first = Events.check_question(frame)
    if case == "other_ending":
        lines[-1] = "克罗默已经精神涣散。"
    second = Events.check_question(frame.copy())
    if case not in ("ok", "period", "same", "reverse"):
        assert second is None
        return
    assert first == (title, sin, 2080)
    assert Events.question_advanced(first, second) is (case in ("ok", "period"))


@pytest.mark.parametrize("title,pair,heading,x", [
    ("谁来放下石头？", "怠惰/忧郁有利", "怠情/忧郁有利", 349),
    ("应该让谁去呢？", "傲慢/嫉妒有利", "业姿傲慢/嫉妒有利", 224),
])
@pytest.mark.parametrize("fault", [
    "ok", "shift", "low", "changed", "price", "button", "active", "dark", "still", "one_region", "different",
])
def test_bright_intro_needs_both_printed_lines_and_independent_motion(monkeypatch, title, pair, heading, x, fault):
    from module.ocr import ocr

    f = np.zeros((1440, 2560), dtype=np.uint8)
    f[207:504, 1450:2310] = 80 if fault == "dark" else 170
    if fault == "button":
        f[560:730, 1499:2285] = 154
    if fault == "active":
        f[312:326, 35:56] = 150
    f[242:322, 273:400] = np.tile(np.arange(127, dtype=np.uint8)+80, (80, 1))
    f[255:306, 1120:1180] = np.tile(np.arange(60, dtype=np.uint8)*3, (51, 1))
    boxes = np.array([[[x, 66], [646, 66], [646, 116], [x, 116]],
                      [[296, 160], [546, 160], [546, 206], [296, 206]]])
    header = SimpleNamespace(txts=(heading, title), scores=(.91, .7 if fault == "low" else .99),
                             boxes=boxes + (65 if fault == "shift" else 0))

    def read(image):
        h, w = np.asarray(image).shape[:2]
        if w > 800:
            return header
        if w > 450:
            return _read("消耗狂气？" if fault == "price" else title)
        if w >= 300:
            return _read("色欲/暴食有利" if fault == "changed" else pair)
        return _read("")

    monkeypatch.setattr(ocr, "run", read)
    first = Events.check_question(Image.fromarray(f))
    if fault not in ("ok", "still", "one_region", "different"):
        assert first is None
        return
    assert first[:2] == (title, pair)
    if fault != "still":
        f[242:322, 273:400] += 10
    if fault not in ("still", "one_region"):
        f[255:306, 1120:1180] += 12
    second = Events.check_question(Image.fromarray(f))
    if fault == "different":
        second = ("其他", *second[1:])
    assert Events.question_advanced(first, second) is (fault == "ok")


@pytest.mark.parametrize("case", [
    "ok", "stale", "changed_score", "other", "clock_back", "paused", "pending", "continue", "not_selected",
    "bones", "failed", "late", "repeated_frame", "other_action", "reversed", "different",
])
def test_post_roll_requires_new_narration_and_never_repeats(monkeypatch, case):
    from tasks.mirror import mirror

    run = object.__new__(mirror.Mirror)
    run.floor, run.progress_heartbeat, run.defense_for_solo = 5, None, False
    run.event_total_time = run.event_times = 0
    count, clicks = [], []

    def find(name, **kwargs):
        if name == "event/skip_assets.png":
            return (2264, 1296)
        if name == "event/perform_the_check_feature_assets.png":
            return len(count) == 1 and case != "not_selected"
        return name == "mirror/road_in_mir/legend_assets.png" and len(count) == 29

    def roll(_):
        i = len(count)
        if case == "late" and i < 25:
            return None
        later = i > (26 if case == "late" else 9)
        face = "22" if case in {"bones", "failed"} else "11"
        if case == "different" and later:
            face = "12"
        score = "18" if later and case == "changed_score" else {"bones": "22", "failed": "19"}.get(case, "16")
        clock = 100+i*10
        if later and case in ("clock_back", "repeated_frame", "reversed"):
            clock = {"clock_back": 10, "repeated_frame": 600, "reversed": 650-i}[case]
        return face, score, clock, not later

    def story(before, current, threshold):
        assert threshold == ("22" if case == "bones" else "11")
        return case not in ("other", "stale")

    monkeypatch.setattr(mirror, "auto", SimpleNamespace(
        find_element=find, screenshot=object(), mouse_to_blank=lambda **kw: None, click_element=lambda name, **kw: (
            case == "other_action" and len(count) == 10 and name == "event/proceed_assets.png"),
        mouse_click_blank=lambda **kw: clicks.append((len(count), kw))))
    monkeypatch.setattr(mirror.cfg, "set_win_size", 1440)
    monkeypatch.setattr(mirror, "retry", lambda: count.append(True))
    monkeypatch.setattr(mirror.event_handling, "decision_event_handling", lambda: True)
    monkeypatch.setattr(mirror.event_handling, "pending_sinner_check",
                        lambda _: case == "pending" and len(count) > 9)
    monkeypatch.setattr(mirror.event_handling, "check_continue_visible", lambda _: case == "continue")
    monkeypatch.setattr(mirror.event_handling, "completed_roll", roll)
    monkeypatch.setattr(mirror.event_handling, "new_roll_story", story)
    monkeypatch.setattr(mirror.event_handling, "check_question", lambda _: None)
    monkeypatch.setattr(run, "_is_event_skip_button_active", lambda *a: case == "paused" and len(count) > 9)
    run.event_handling()
    expected = 0 if case == "not_selected" else 2 if case in ("ok", "late", "bones") else 1
    assert len(clicks) == expected
    assert all(kw == {"coordinate": (35, 315), "times": 1} for _, kw in clicks)


@pytest.mark.parametrize("case", [
    "ok", "stale", "single_region", "incomplete", "other", "low", "price", "heading", "dark", "no_rec", "choice",
])
def test_chicken_debate_needs_full_page_cue_and_two_moving_regions(monkeypatch, case):
    from module.ocr import ocr

    lines = ["几个人挡住了前进的路线。", "他们坐在桌前，互相大声争吵着。", "看这多肉的一块！丰富的汁水正在顺着那些甘美肉质的纤维流淌",
             "这就是鸡肉存在的意义！", "大错特错。这一块有着纯净的口味，没有一点油脂会玷污你的舌尖。",
             "这才是真正的好货。", "两个人同时转身看向了过来。", "“嘿，那边的！告诉我们哪个更好！"]
    if case == "incomplete":
        lines.pop()
    if case == "other":
        lines[-1] = "另外一句话！"
    if case == "price":
        lines[4] = "是否消耗经费？"

    def read(image):
        h, w = np.asarray(image).shape[:2]
        if w == 860:
            return _read("确认") if case == "heading" else SimpleNamespace(txts=(), scores=())
        if w == 99:
            return _read("RE" if case == "no_rec" else "REC")
        return SimpleNamespace(txts=lines, scores=[.99]*(len(lines)-1)+[.72 if case == "low" else .99])

    f = np.zeros((1440, 2560), dtype=np.uint8)
    f[1011:1030, 157:694:2] = 180
    if case == "choice":
        f[677:712, 1699:2144] = 165
    f[242:322, 273:400] = np.tile(np.arange(127, dtype=np.uint8), (80, 1))
    f[255:306, 1120:1180] = np.tile(np.arange(60, dtype=np.uint8), (51, 1))
    monkeypatch.setattr(ocr, "run", read)
    marker = iter([case != "dark", False])
    monkeypatch.setattr(Events, "_page_marker", staticmethod(lambda _: next(marker)))
    first = Events.check_question(Image.fromarray(f))
    if case in {"incomplete", "price", "low", "other", "choice", "heading", "no_rec"}:
        assert first is None
        return
    assert first is not None
    if case != "stale":
        f[242:322, 273:400] += 9
    if case not in ("stale", "single_region"):
        f[255:306, 1120:1180] += 5
    second = Events.check_question(Image.fromarray(f))
    assert second is not None
    assert Events.question_advanced(first, second) is (case == "ok")

@pytest.mark.parametrize("threshold", ["11", "16", "22"])
@pytest.mark.parametrize("issue", [
    "ok", "background", "stale", "one_change", "partial", "mismatched", "faded", "active_skip", "unknown",
    "other_size", "weak", "extra", "missing_line",
])
def test_result_story_needs_new_ink_and_complete_matching_lines(monkeypatch, threshold, issue):
    from module.ocr import ocr

    old = np.zeros((1440, 2560), dtype=np.uint8)
    old[207:504, 1450:2310] = 170
    if issue == "background":
        old[796:840, 817:1112] = 198
    new = old.copy()
    new[678:705, 161:735:2] = 200
    if threshold in ("16", "22"):
        new[723:752, 201:1118:2] = 200
    if threshold == "16":
        new[767:797, 201:1118:2] = 200
    if issue == "active_skip":
        new[1279:1300, 2200:2300] = 192
    if issue == "stale":
        old = new.copy()
    if issue == "faded":
        new[207:504, 1450:2310] = 98
    if issue == "one_change":
        old[:, 480:] = new[:, 480:]
        if threshold == "16":
            old[765:803] = new[765:803]
    if issue == "missing_line":
        new[675:786, 480:] = 0
    rabbit = ["这是只兔子。它那长长的耳朵证实了这点。"]
    bones = ["在骨头碎片之间找到了仿佛在与我沟通的骨头。", "我无法确定这是否就",
             "是我所寻觅之物。或许我只是随意为那之间的某具白骨赋予了意义。"]
    words = rabbit if (threshold == "11") != (issue == "mismatched") else bones
    if threshold == "16" and issue != "mismatched":
        words = ["渐渐涌上心头的悲伤席卷了罪人良秀。", "骑士的手所触之处，都蒙绕着彻骨的寒意。",
                 "这余留下来的究竟是自尊还是绝望，尚且无从得知。"]
    if issue == "extra":
        words += ["确认"]
    if issue == "partial":
        words[-1] = words[-1][:-2]
    scores = [.99] * len(words)
    if issue == "weak":
        scores[-1] = .92
    monkeypatch.setattr(ocr, "run", lambda _: SimpleNamespace(txts=words, scores=scores))
    before = Image.fromarray(old)
    if issue == "other_size":
        before = before.resize((1280, 720))
    assert Events.new_roll_story(before, Image.fromarray(new), "10" if issue == "unknown" else threshold) is (
        issue in ("ok", "background"))


@pytest.mark.parametrize("height", [720, 1080, 1440])
@pytest.mark.parametrize("issue", [
    "ok", "wrong", "uncertain", "incorrect_pair", "low", "no_rec", "extra", "bad_title", "moved", "no_clock",
])
def test_wrath_requires_an_exact_second_read_not_a_character_substitution(monkeypatch, height, issue):
    from module.ocr import ocr

    title, pair = "应该让谁上前？", "暴怒/忧郁有利"
    scale = height / 1440
    frame = np.zeros((height, round(2560*scale)), np.uint8)
    frame[round(333*scale):round(389*scale), round(1530*scale):round(2248*scale)] = 180
    boxes = np.array([[(351, 68), (645, 68), (645, 115), (351, 115)],
                      [(298, 161), (546, 161), (546, 202), (298, 202)]]) * scale
    if issue == "moved":
        boxes += 50

    def read(area):
        w = area.shape[1]
        if w == round(2310*scale)-round(1450*scale):
            return SimpleNamespace(txts=(pair, title), scores=(.99 if scale == 1 else .93, .99), boxes=boxes)
        if w == 960:
            return SimpleNamespace(txts=(pair, title), scores=(.99, .98))
        if w < 140:
            return _read("RE" if issue == "no_rec" else "REC")
        if w == round(2150*scale)-round(1630*scale):
            return _read("另一个问题？" if issue == "bad_title" else title)
        if w == round(2110*scale)-round(1788*scale):
            return SimpleNamespace(txts=("暴食/忧郁有利" if issue == "incorrect_pair" else "暴怒/优郁有利",),
                                   scores=(.97 if issue == "uncertain" else .92,))
        word = "暴怒/优郁有利" if issue == "wrong" else pair
        if issue == "extra":
            return SimpleNamespace(txts=(pair, "是否"), scores=(.99, .99))
        return SimpleNamespace(txts=(word,), scores=(.91 if issue == "low" else .98,))

    monkeypatch.setattr(ocr, "run", read)
    monkeypatch.setattr(Events, "intro_clock", staticmethod(lambda _: None if issue == "no_clock" else 881))
    assert Events.check_question(frame) == ((title, pair, 881) if issue == "ok" else None)


@pytest.mark.parametrize("case", [
    "first_missed", "second_missed", "one_only", "weak", "same", "reset", "change", "skip", "unrelated", "pending",
    "interrupted", "replaced",
])
def test_snowy_timer_can_use_fresh_adjacent_frames_only(monkeypatch, case):
    from tasks.mirror import mirror

    run = object.__new__(mirror.Mirror)
    run.floor, run.progress_heartbeat, run.defense_for_solo = 5, None, False
    run.event_total_time = run.event_times = 0
    frames, reads, clicks = [], [], []

    def find(name, **kw):
        if name == "event/skip_assets.png":
            return (2264, 1296)
        return name == "mirror/road_in_mir/legend_assets.png" and len(frames) == 14

    def question(_):
        now = len(frames)
        reads.append(now)
        if ((case != "replaced" and now == (7 if case != "second_missed" else 8)) or case == "weak"
                or (case == "one_only" and now != 8)):
            return None
        name = "其他题目？" if case == "unrelated" or (case == "change" and now >= 9) else "让哪位罪人带上礼物？"
        stamp = {"same": 750, "reset": 810-now}.get(case, 700+now*10)
        return name, "暴怒/暴食有利" if case == "replaced" and now == 8 else "怠情/暴食有利", stamp

    monkeypatch.setattr(mirror, "auto", SimpleNamespace(
        screenshot=object(), find_element=find, mouse_to_blank=lambda **kw: None,
        click_element=lambda name, **kw: case == "interrupted" and len(frames) == 9 and name == "event/proceed_assets.png",
        mouse_click_blank=lambda **kw: clicks.append((len(frames), kw))))
    monkeypatch.setattr(mirror, "retry", lambda: frames.append(True))
    monkeypatch.setattr(mirror.cfg, "set_win_size", 1440)
    monkeypatch.setattr(mirror.event_handling, "check_question", question)
    monkeypatch.setattr(mirror.event_handling, "pending_sinner_check", lambda _: case == "pending")
    monkeypatch.setattr(run, "_is_event_skip_button_active", lambda *a: case == "skip" and len(frames) == 9)
    run.event_handling()
    target = {"first_missed": 9, "second_missed": 10}.get(case)
    assert clicks == ([(target, {"coordinate": (35, 315), "times": 1})] if target else [])
    assert len(reads) <= (2 if case in ("weak", "unrelated") else 4)


@pytest.mark.parametrize("height", [1440, 1080, 720])
@pytest.mark.parametrize("fault", [
    "ok", "translated", "prompt", "weak", "split", "panel", "modal", "faded", "card_move",
    "wrong_pair", "clock", "rec", "still", "one_area", "different", "weak_rec", "weak_pair",
])
def test_pole_question_requires_exact_text_and_both_recording_marks(monkeypatch, height, fault):
    from module.ocr import ocr

    title = "让哪位罪人去把电线杆拔出来？"
    affinity = "傲慢/嫉妒有利"
    frame = np.zeros((1440, 2560), np.uint8)
    frame[207:504, 1450:2310] = 70 if fault == "faded" else 170
    frame[242:322, 273:400] = 242
    frame[240:310, 145:265] = np.tile(np.arange(120, dtype=np.uint8) + 35, (70, 1))
    frame[244:319, 1160:1270] = np.tile(np.arange(110, dtype=np.uint8) + 55, (75, 1))
    if fault == "panel":
        frame[640:720, 1465:2010] = 162
    labels = ["业傲慢/嫉炉有利" if height == 720 else "姿傲慢/嫉妒有利", title]
    boxes = [[226 if height == 720 else 273, 64, 647, 117], [165, 163, 681, 201]]
    if height == 1080:
        labels.insert(0, "业")
        boxes.insert(0, [233, 72, 292, 107])
    if fault == "split":
        labels.insert(0, "未知")
        boxes.insert(0, [233, 72, 292, 107])
    if fault == "card_move":
        boxes[-1][0] += 48
    if fault in ("translated", "modal"):
        labels[-2] = "姿傲慢/色欲有利" if fault == "translated" else "是否确认"
    coords = np.array([[[x, y], [r, y], [r, b], [x, b]] for x, y, r, b in boxes])
    header = SimpleNamespace(txts=labels, scores=[.87]*(len(labels)-1)+[.81 if fault == "weak" else .98],
                             boxes=coords*height/1440)

    def recognize(crop):
        h, w = np.asarray(crop).shape[:2]
        if (h, w) == (round(504*height/1440)-round(207*height/1440),
                      round(2310*height/1440)-round(1450*height/1440)):
            return header
        if w == 630:
            return _read("应该让谁去呢？" if fault == "prompt" else title)
        if w in (335, 322):
            if fault == "weak_pair":
                return SimpleNamespace(txts=(affinity,), scores=(.74,))
            return _read("傲慢/色欲有利" if fault == "wrong_pair" else affinity)
        if w == 113:
            return _read("00:09" if fault == "clock" else "00:00")
        if w == 110:
            return SimpleNamespace(txts=("???",) if fault == "rec" else ("REC",),
                                   scores=(.74 if fault == "weak_rec" else .99,))
        return _read("")

    monkeypatch.setattr(ocr, "run", recognize)

    def read():
        return Events.check_question(Image.fromarray(frame).resize((height*16//9, height)))

    first = read()
    if fault not in ("ok", "still", "one_area", "different"):
        assert first is None
        return
    assert first[:2] == (title, affinity)
    if fault != "still":
        frame[240:310, 145:265] += 8
    if fault not in ("still", "one_area"):
        frame[244:319, 1160:1270] += 6
    second = read()
    if fault == "different":
        second = (*Events.PRIDE_QUESTION, second[2])
    assert Events.question_advanced(first, second) is (fault == "ok")


@pytest.mark.parametrize("fault", [
    "ok", "long_title", "moved", "bad_icon", "weak", "weak_title", "extra", "price", "choice", "dim",
    "no_rec", "other_title", "other_pair", "weak_pair", "no_clock", "frozen", "reverse", "changed",
])
def test_short_wrath_lust_card_requires_its_own_title_and_clean_pair(monkeypatch, fault):
    from module.ocr import ocr

    title, pair = "应该让谁上前？", "暴怒/色欲有利"
    frame = np.zeros((1440, 2560), np.uint8)
    frame[338:378, 1532:2242] = 90 if fault == "dim" else 180
    if fault == "choice":
        frame[550:920, 1550:2210] = 128
    boxes = np.array([[[275, 60], [651, 60], [651, 123], [275, 123]],
                      [[298, 161], [547, 162], [547, 201], [298, 201]]])
    if fault == "long_title":
        boxes[1, :, 0] = [279, 566, 566, 279]
    if fault == "moved":
        boxes[0] += 35
    heading = {"bad_icon": "茶" + pair, "price": "购买"}.get(fault, "茗" + pair)
    words = [heading, title]
    scores = [.84 if fault == "weak" else .885, .93 if fault == "weak_title" else .985]
    if fault == "extra":
        words.insert(0, "未知")
        scores.insert(0, .99)

    def read(area):
        if area.shape[1] == 860:
            return SimpleNamespace(txts=words, scores=scores, boxes=boxes)
        if area.shape[1] == 520:
            return _read("让哪位罪人上前？" if fault == "other_title" else title)
        if area.shape[1] == 110:
            return _read("RE" if fault == "no_rec" else "REC")
        assert area.shape[1] == 335
        return SimpleNamespace(txts=("暴怒/忧郁有利" if fault == "other_pair" else pair,),
                               scores=(.94 if fault == "weak_pair" else .961,))

    stamps = iter((2659, {"no_clock": None, "frozen": 2659, "reverse": 2658}.get(fault, 2906)))
    monkeypatch.setattr(ocr, "run", read)
    monkeypatch.setattr(Events, "intro_clock", staticmethod(lambda _: next(stamps)))
    first, second = Events.check_question(frame), Events.check_question(frame.copy())
    if fault not in ("ok", "frozen", "reverse", "changed"):
        assert second is None
        return
    assert first == (title, pair, 2659)
    if fault == "changed":
        second = (*Events.WRATH_QUESTION, second[2])
    assert Events.question_advanced(first, second) is (fault == "ok")


@pytest.mark.parametrize("pair", ["暴怒/色欲有利", "色欲/暴食有利"])
@pytest.mark.parametrize("height", [720, 1080, 1440])
@pytest.mark.parametrize("fault", ["ok", "shift", "weak", "other", "prompt", "icon", "dim", "choice", "rec",
                                   "title", "pair", "price", "frozen", "missing", "shift_title", "extra",
                                   "weak_title", "nan", "reverse", "cross"])
def test_step_forward_needs_intact_question_and_moving_clock(monkeypatch, pair, height, fault):
    from module.ocr import ocr

    scale = height / 1440
    question = "让哪位罪人上前？"
    gluttony = pair == "色欲/暴食有利"
    frame = np.zeros((height, round(2560*scale)), np.uint8)
    frame[round(338*scale):round(378*scale), round(1532*scale):round(2242*scale)] = 85 if fault == "dim" else 180
    if fault == "choice":
        frame[round(550*scale):round(920*scale), round(1550*scale):round(2210*scale)] = 128
    left, top, right, bottom = (312, 68, 646, 114) if height == 720 else (274, 59, 651, 124)
    if gluttony:
        left, top, right, bottom = 223, 61, 650, 122
    boxes = np.array([[[left, top], [right, top], [right, bottom], [left, bottom]],
                      [[279, 161], [566, 161], [566, 202], [279, 202]]], dtype=float) * scale
    if fault == "shift":
        boxes[0] += 25 * scale
    if fault == "shift_title":
        boxes[1] += 25 * scale
    if fault == "nan":
        boxes[0, 2, 1] = np.nan
    heading = ("" if height == 720 else "茗") + pair
    main_title = question
    scores = [.93 if height == 720 else .854, .924]
    if gluttony:
        heading = ("基必" if height == 1080 else "茗必") + pair
        main_title = "让哪位罪人止前？" if height == 1440 else question
        scores = [.84004, .93042] if height == 1440 else [.859, .97]
    heading = {"icon": "茶"+pair, "price": "购买", "other": "暴怒/嫉妒有利"}.get(fault, heading)
    if fault == "weak":
        scores[0] = .80
    if fault == "weak_title":
        scores[1] = .85
    if fault == "prompt":
        main_title = "让哪位罪人靠近？" if gluttony else "让哪位罪人止前？"
    full = SimpleNamespace(txts=[heading, main_title], scores=scores, boxes=boxes)

    if fault == "extra":
        full.txts.append("领取")
        full.scores.append(.99)

    def read(crop):
        width = crop.shape[1] / scale
        if abs(width-860) < 3:
            return full
        if abs(width-520) < 3:
            return _read("让哪位罪人尝试？" if fault == "title" else question)
        if abs(width-328) < 3:
            if fault == "cross":
                return _read("暴怒/色欲有利" if gluttony else "色欲/暴食有利")
            return _read("色欲有利" if fault == "pair" else pair)
        if abs(width-88) < 3:
            return _read("RE" if fault == "rec" else "REC")
        return _read("")

    clock = iter([2013, {"missing": None, "frozen": 2013, "reverse": 2012}.get(fault, 2023)])
    monkeypatch.setattr(ocr, "run", read)
    monkeypatch.setattr(Events, "intro_clock", staticmethod(lambda f: next(clock)))
    a, b = Events.check_question(frame), Events.check_question(frame.copy())
    if fault in ("ok", "frozen", "reverse"):
        assert a == (question, pair, 2013)
        assert Events.question_advanced(a, b) == (fault == "ok")
    else:
        assert b is None


@pytest.mark.parametrize("height", [720, 1080, 1440])
@pytest.mark.parametrize("fault", ["ok", "moved", "covered", "button", "weak", "title", "truncated", "misread",
                                   "mismatch", "no_rec", "low_strip", "shifted", "clock", "prompt", "extra"])
def test_three_affinities_need_the_whole_line_and_recording(monkeypatch, height, fault):
    from module.ocr import ocr

    frame = np.zeros((1440, 2560), np.uint8)
    frame[338:378, 1532:2242] = 90 if fault == "covered" else 176
    if fault == "button":
        frame[550:920, 1550:2210] = 151
    image = Image.fromarray(frame).resize((round(2560*height/1440), height))
    question, line = "应该让谁完成？", "怠情/色欲/傲慢有利"
    words = [{"misread": "怠情/色饮/傲慢有利", "prompt": "购买"}.get(fault, line), question]
    if fault == "extra":
        words.insert(0, "未知")
    boxes = np.array([[[324, 69], [731, 69], [731, 114], [324, 114]],
                      [[298, 161], [546, 161], [546, 202], [298, 202]]], dtype=float)
    if fault == "moved":
        boxes[1] += 35
    if fault == "shifted":
        boxes[0, :, 0] -= 90
    heading = SimpleNamespace(txts=words, scores=[.89 if fault == "weak" else .93, .98], boxes=boxes*height/1440)

    def read(crop):
        width = crop.shape[1]*1440/height
        if abs(width-860) < 3:
            return heading
        if abs(width-520) < 3:
            return _read("应该让谁去呢？" if fault == "title" else question)
        if abs(width-478) < 3:
            text = {"truncated": "怠情/色欲有利", "mismatch": "色欲/怠情/傲慢有利"}.get(fault, line)
            return SimpleNamespace(txts=[text], scores=[.94 if fault == "low_strip" else .96])
        if abs(width-88) < 3:
            return _read("RE" if fault == "no_rec" else "REC")
        return _read("")

    monkeypatch.setattr(ocr, "run", read)
    monkeypatch.setattr(Events, "intro_clock", staticmethod(lambda _: None if fault == "clock" else 2618))
    assert Events.check_question(image) == ((question, line, 2618) if fault == "ok" else None)


@pytest.mark.parametrize("height", [1440, 1080, 720])
@pytest.mark.parametrize("issue", [
    "moving", "frozen", "one_area", "jump", "weak", "extra", "wrong_title", "weak_title", "wrong_pair",
    "weak_pair", "shifted", "dim", "occupied", "margin", "changed", "no_texture", "invalid",
])
def test_fairy_choice_checks_both_lines_and_moving_recording(monkeypatch, height, issue):
    from module.ocr import ocr

    title, pair = "该如何抉择？", "暴食/忧郁有利"
    scale = height / 1440
    frame = np.zeros((1440, 2560), dtype=np.uint8)
    frame[207:504, 1450:2310] = 70 if issue == "dim" else 178
    frame[365:400, 1820:1880] = 35
    if issue == "occupied":
        frame[600:890, 1570:2120] = 150
    if issue == "margin":
        frame[300:314, 38:52] = 206
    other = frame.copy()
    for i, (left, top, right, bottom) in enumerate(((273, 242, 400, 322), (1155, 248, 1178, 290))):
        frame[top:bottom, left:right] = 60
        if issue != "no_texture":
            frame[top:bottom, left:(left+right)//2] = 162
        motion = 0 if issue == "frozen" or (i and issue == "one_area") else 35 if issue == "jump" else 10
        other[top:bottom, left:right] = frame[top:bottom, left:right] + motion
    boxes = np.array([[[350, 69], [645, 69], [645, 114], [350, 114]],
                      [[318, 162], [529, 162], [529, 201], [318, 201]]], dtype=float) * scale
    if issue == "shifted":
        boxes[0] += 32 * scale
    if issue == "invalid":
        boxes[0, 0, 0] = np.nan

    def read(crop):
        width = crop.shape[1]
        if abs(width/scale - 860) < 3:
            words = [pair, title]
            if issue == "extra":
                words.insert(0, "购买")
            return SimpleNamespace(txts=words, scores=[.87 if issue == "weak" else .967, .867], boxes=boxes)
        if width in (650, 975):
            assert set(np.unique(crop)) == {0, 255}
            return SimpleNamespace(txts=["该如何快择？" if issue == "wrong_title" else title],
                                   scores=[.85 if issue == "weak_title" else .96])
        if abs(width/scale - 322) < 3:
            return SimpleNamespace(txts=["暴食/优郁有利" if issue == "wrong_pair" else pair],
                                   scores=[.94 if issue == "weak_pair" else .97])
        return _read("")

    monkeypatch.setattr(ocr, "run", read)
    shots = [Image.fromarray(a).resize((round(2560*scale), height)) for a in (frame, other)]
    a, b = (Events.check_question(f) for f in shots)
    if issue in ("frozen", "one_area", "jump", "changed", "moving"):
        assert a and b and a[:2] == b[:2] == (title, pair)
        if issue == "changed":
            b = title, "忧郁/怠惰有利", b[2]
        assert Events.question_advanced(a, b) == (issue == "moving")
    else:
        assert a is None and b is None


@pytest.mark.parametrize("case", ["rabbit", "bones", "knight", "needle", "old", "gap", "frozen", "missed", "pending", "other_action"])
def test_late_roll_story_interrupts_only_the_passive_wait_and_requires_new_frames(monkeypatch, case):
    from tasks.mirror import mirror

    run = object.__new__(mirror.Mirror)
    run.floor, run.progress_heartbeat, run.defense_for_solo = 4, None, False
    run.event_total_time = run.event_times = 0
    samples, waits, inputs, records = [], [], [], []
    threshold = {"bones": "22", "knight": "16", "needle": "14"}.get(case, "11")
    score = "22" if case == "bones" else "16"

    def capture():
        samples.append(len(samples) + 1)
        controller.screenshot = Image.new("L", (8, 8), len(samples))
        return True

    def find(name, **kw):
        if name == "event/skip_assets.png":
            return (2264, 1296)
        if name == "event/perform_the_check_feature_assets.png":
            return len(samples) == 1
        if name == "event/choices_assets.png":
            return case == "gap" and len(samples) == 27
        return False

    def roll(image):
        n = len(samples)
        if n < 25 or (26 < n <= 32):
            return None
        if n > 32 and case == "frozen":
            return threshold, score, 1674, False
        if n > 32 and case == "missed":
            return threshold, "15", 1600+n, False
        return threshold, score, 1600+n, n <= 26

    def story(before, now, value):
        assert value == threshold and before.getpixel((0, 0)) == 26 and now is controller.screenshot
        return len(samples) > 32 and case != "old"

    def record(stage, metadata, screenshot):
        records.append((stage, metadata, screenshot.getpixel((0, 0))))

    def click(**kw):
        assert kw == {"coordinate": (35, 315), "times": 1}
        inputs.append(len(samples))

    controller = SimpleNamespace(
        find_element=find, sleep=waits.append, take_screenshot=capture,
        click_element=lambda name, **kw: (case == "other_action" and len(samples) == 27
                                          and name == "event/proceed_assets.png"),
        mouse_to_blank=lambda **kw: None, mouse_click_blank=click)
    run.expert_advisor = SimpleNamespace(record_stage=record)
    monkeypatch.setattr(mirror, "auto", controller)
    monkeypatch.setattr(mirror, "retry", capture)
    monkeypatch.setattr(mirror, "back_init_menu", lambda: None)
    monkeypatch.setattr(mirror.cfg, "set_win_size", 1440)
    monkeypatch.setattr(run, "_late_event_transition", lambda _: len(inputs) == 2)
    monkeypatch.setattr(run, "_is_event_skip_button_active", lambda *a: False)
    monkeypatch.setattr(mirror.event_handling, "intro_clock", lambda *a, **kw: 1600+len(samples))
    monkeypatch.setattr(mirror.event_handling, "decision_event_handling", lambda: True)
    monkeypatch.setattr(mirror.event_handling, "pending_sinner_check",
                        lambda _: case == "pending" and len(samples) > 32)
    monkeypatch.setattr(mirror.event_handling, "check_continue_visible", lambda _: False)
    monkeypatch.setattr(mirror.event_handling, "check_result_visible", lambda _: True)
    monkeypatch.setattr(mirror.event_handling, "completed_roll", roll)
    monkeypatch.setattr(mirror.event_handling, "new_roll_story", story)
    run.event_handling()
    assert len(waits) == (36 if case in {"old", "gap", "other_action"} else 3)
    if case == "needle":
        assert run._pending_needle_award[:2] == (4, 1637)
    else:
        assert run._pending_needle_award is None
    if case in {"rabbit", "bones", "knight", "needle"}:
        assert inputs == [26, 37] and not records
    else:
        assert inputs == [26]
        assert len(records) == 3
        name, data, source = records[0]
        assert name == "mirror_roll_before_f4" and source == data["iteration"] == 26
        assert data["threshold"] == threshold and data["score"] == score and data["clock"] == 1626
        assert data["continuous"] is (case not in {"gap", "other_action"})
        assert [e[0] for e in records[1:]] == ["mirror_intro_timeout_f4"] * 2


@pytest.mark.parametrize("rose", [True, False])
@pytest.mark.parametrize("case", ["ok", "moved", "noise", "shade", "other", "weak", "rec", "multiple", "wrong_pair",
                                  "wrong_question", "no_clock", "busy", "modal"])
def test_refracted_check_requires_the_known_icon_layout_and_exact_second_read(monkeypatch, rose, case):
    from module.ocr import ocr

    prompt, pair = (("让哪位罪人折断它的荆棘？", "色欲/嫉妒有利") if rose
                    else ("哪位罪人能阻止那人影？", "傲慢/嫉妒有利"))
    frame = np.zeros((1440, 2560), np.uint8)
    frame[330:462, 1490:2250] = 90 if case == "shade" else 186
    if case == "busy":
        frame[601:870, 1610:1980] = 180
    if case == "modal":
        frame[300:340, 22:60] = 200
    words = ["茗姆色", pair, prompt] if rose else ["婆"+pair, "12", prompt]
    bounds = ([[225, 63, 373, 119], [349, 69, 645, 114], [203, 161, 643, 202]] if rose
              else [[273, 64, 647, 119], [239, 77, 274, 100], [223, 162, 623, 201]])
    boxes = np.array([[[a, b], [c, b], [c, d], [a, d]] for a, b, c, d in bounds])
    if case == "moved":
        boxes[0] += 54
    if case == "noise":
        words[0 if rose else 1] = "重试"
    if case == "other":
        words[-1] = "哪位罪人能阻止其他人？"

    def read(area):
        if area.shape[1] == 860:
            scores = (.58, .97, .98) if rose else (.85, .68, .98)
            return SimpleNamespace(txts=words, scores=scores, boxes=boxes)
        if area.shape[1] == 88:
            return _read("RE" if case == "rec" else "REC")
        if area.shape[1] == 520:
            return _read("其他问题？" if case == "wrong_question" else prompt)
        if case == "multiple":
            return SimpleNamespace(txts=(pair, "确认"), scores=(.98, .97))
        return SimpleNamespace(txts=("暴食/色欲有利" if case == "wrong_pair" else pair,),
                               scores=(.86 if case == "weak" else .98,))

    monkeypatch.setattr(ocr, "run", read)
    monkeypatch.setattr(Events, "intro_clock", lambda _: None if case == "no_clock" else 1096)
    assert Events.check_question(Image.fromarray(frame)) == ((prompt, pair, 1096) if case == "ok" else None)


@pytest.mark.parametrize("case", ["rose", "short", "other", "frozen", "back", "changed", "pending", "extra",
                                  "knight", "knight_wrong", "knight_extra", "knight_pending", "knight_back"])
def test_rose_prompt_follows_only_the_matching_narration(monkeypatch, case):
    from tasks.mirror import mirror

    run = object.__new__(mirror.Mirror)
    run.floor, run.progress_heartbeat = 7, None
    run.event_total_time = run.event_times = 0
    samples, clicks = [], []

    def find(name, **kw):
        if name == "event/skip_assets.png":
            return (2264, 1296)
        return name == "mirror/road_in_mir/legend_assets.png" and len(samples) == 27

    def page(_):
        n = len(samples)
        if case.startswith("knight"):
            if n <= 8:
                return "骑士伸出手来，在她冰冷的触摸之下，难以忍受的悲伤如潮水般涌来。", "narration", 900+n
            if case == "knight_wrong":
                return "应该让谁上前？", "傲慢有利", 1100+n
            return "哪位罪人能够获得骑士的加护？", "傲慢有利", n if case == "knight_back" else 1100+n
        if n <= 8:
            return ("另一段话。" if case == "other" else
                    "近看，那荆棘更为挣，更为锋利。" if case == "short" else
                    "寄宿着血液的花瓣，宛如随时会滴落鲜血般红艳。茎上长满了锋利的棘刺，令人毛骨悚然。"), "narration", 900+n
        if case == "changed" and n % 2:
            return "哪位罪人能阻止那人影？", "傲慢/嫉妒有利", 1100+n
        return "让哪位罪人折断它的荆棘？", "色欲/嫉妒有利", {"frozen": 1100, "back": n}.get(case, 1100+n)

    monkeypatch.setattr(mirror, "auto", SimpleNamespace(
        screenshot=object(), find_element=find, click_element=lambda name, **kw:
        case in ("extra", "knight_extra") and name == "event/continue_assets.png" and len(samples) == 12,
        mouse_to_blank=lambda **kw: None, mouse_click_blank=lambda **kw: clicks.append((len(samples), kw))))
    monkeypatch.setattr(mirror, "retry", lambda: samples.append(True))
    monkeypatch.setattr(mirror.cfg, "set_win_size", 1440)
    monkeypatch.setattr(mirror.event_handling, "check_question", page)
    monkeypatch.setattr(mirror.event_handling, "pending_sinner_check", lambda _: case in ("pending", "knight_pending") and len(samples) > 8)
    monkeypatch.setattr(run, "_is_event_skip_button_active", lambda *a: False)
    run.event_handling()
    expected = [8, 13] if case in {"rose", "short", "knight"} else [8]
    assert clicks == [(n, {"coordinate": (35, 315), "times": 1}) for n in expected]


@pytest.mark.parametrize("height", [720, 1080, 1440])
@pytest.mark.parametrize("case", [
    "ok", "typo", "weak", "wrong_title", "mismatch", "split", "other", "extra", "bad_rec", "dim", "frozen",
])
def test_single_envy_requires_exact_independent_heading_and_live_clock(monkeypatch, height, case):
    from module.ocr import ocr

    scale = height / 1440
    image = np.zeros((height, round(2560*scale)), np.uint8)
    image[round(325*scale):round(460*scale), round(1490*scale):round(2250*scale)] = 85 if case == "dim" else 172
    title, affinity = "让哪位罪人上前？", "嫉妒有利"
    reads = []

    def read(area):
        w = area.shape[1]
        if w == round(2310*scale)-round(1450*scale):
            words = ["嫉炉有利" if case == "other" else affinity, "让哪位罪人止前？" if case == "typo" else title]
            if case == "extra":
                words.insert(0, "新消息")
            return SimpleNamespace(txts=words, scores=[.99]*(len(words)-1)+[.943])
        if w == round(2150*scale)-round(1630*scale):
            return _read("让哪位罪人止前？" if case == "wrong_title" else title)
        if w == round(1264*scale)-round(1176*scale):
            return _read("RE" if case == "bad_rec" else "REC")
        reads.append(w)
        if case == "split":
            return SimpleNamespace(txts=(affinity, "其他"), scores=(.99, .99))
        return SimpleNamespace(txts=("色欲有利" if case == "mismatch" else affinity,),
                               scores=(.92 if case == "weak" else .99,))

    monkeypatch.setattr(ocr, "run", read)
    times = iter([2281, 2281 if case == "frozen" else 2293])
    monkeypatch.setattr(Events, "intro_clock", lambda _: next(times))
    pair = [Events.check_question(Image.fromarray(image)) for _ in range(2)]
    if case in ("ok", "typo", "frozen"):
        assert pair[0] == (title, affinity, 2281)
        assert Events.question_advanced(*pair) is (case != "frozen")
        assert len(reads) == 2
    else:
        assert pair == [None, None]


@pytest.mark.parametrize("fault", ["ok", "question", "low", "wrong", "clock", "prompt", "short", "weak", "other"])
def test_knight_check_needs_exact_question_affinity_and_story(monkeypatch, fault):
    from module.ocr import ocr
    prompt = "哪位罪人能够获得骑士的加护？"
    lines = ["骑士伸出手来，在她冰冷的触摸之下，难以忍受的悲伤如潮水般涌", "来。"]
    pair = "傲慢有利"
    heading = [pair if fault != "wrong" else "暴食有利", prompt]
    if fault == "question":
        heading[1] = "哪位罪人能够获得加护？"
    if fault == "prompt":
        heading += ["购买"]
    if fault == "short":
        lines.pop()
    if fault == "other":
        lines[0] = "她将手伸向我们。"
    def read(area):
        if area.shape[1] == 860:
            return SimpleNamespace(txts=heading, scores=[.92 if fault == "low" else .999] * len(heading))
        return SimpleNamespace(txts=lines, scores=[.89 if fault == "weak" else .99] * len(lines))
    monkeypatch.setattr(ocr, "run", read)
    monkeypatch.setattr(Events, "intro_clock", lambda _: None if fault == "clock" else 2240)
    frame = np.zeros((1440, 2560), np.uint8)
    frame[207:504, 1450:2310] = 170
    image = Image.fromarray(frame)
    assert Events.check_question(image) == ((prompt, pair, 2240) if fault == "ok" else None)


@pytest.mark.parametrize("case", ["ok", "missing", "stale", "other", "weak", "modal", "mismatch"])
def test_needle_result_story_requires_full_new_page(monkeypatch, case):
    from module.ocr import ocr
    old = np.zeros((1440, 2560), dtype=np.uint8)
    old[207:504, 1450:2310] = 170
    new = old.copy()
    new[675:980, 145:1140:2] = 200
    lines = ["动作虽然略显笨拙，但还是用规范的手法缝了起来。", "“叽。", "幸好，鸡似乎感觉不到缝针的痛楚。",
             "缝合刚一结束，那只鸡就扑进了罪人[格里高尔】的怀里，像是想表达感", "激。", "“叽叽！", "罪人[格里高尔]十分困惑。"]
    if case == "stale":
        old[:] = new
    if case == "missing":
        lines.pop()
    if case == "modal":
        lines.append("确认")
    if case == "other":
        lines[2] = "其他判定"
    if case == "mismatch":
        lines[-1] = "罪人[良秀]十分困惑。"
    scores = [.99] * len(lines)
    scores[1] = .71
    if case == "weak":
        scores[3] = .5
    monkeypatch.setattr(ocr, "run", lambda _: SimpleNamespace(txts=lines, scores=scores))
    assert Events.new_roll_story(Image.fromarray(old), Image.fromarray(new), "14") == (case == "ok")


@pytest.mark.parametrize("issue", [
    "ok", "still", "reversed", "shifted_icon", "shifted_pair", "shifted_title", "wrong_icon",
    "strong", "bad_box", "weak_text", "other_pair", "different_title", "bad_pair", "no_rec",
    "choice", "extra", "spend", "wrong_resolution", "missing_clock",
])
def test_courier_requires_known_icon_location_and_two_matching_titles(monkeypatch, issue):
    from module.ocr import ocr

    frame = np.zeros((1440, 2560), np.uint8)
    frame[338:378, 1532:2242] = 170
    if issue == "choice":
        frame[550:920, 1550:2210] = 140
    if issue == "wrong_resolution":
        frame = np.asarray(Image.fromarray(frame).resize((1920, 1080)))
    heading, title = "忧郁/傲慢有利", "让哪位罪人传话？"

    def recognize(patch):
        width = patch.shape[1]
        if width in (860, 645):
            tokens = ["业", heading, title]
            if issue == "extra":
                tokens.insert(0, "另一个选项")
            if issue in ("wrong_icon", "spend"):
                tokens[0] = "X" if issue == "wrong_icon" else "购买"
            if issue == "other_pair":
                tokens[1] = "暴食/傲慢有利"
            scores = [.98 if issue == "strong" else .90, .93 if issue == "weak_text" else .96, .98]
            bounds = [(286, 71, 333, 110), (349, 69, 645, 115), (279, 161, 566, 202)]
            boxes = np.array([[(a,b),(c,b),(c,d),(a,d)] for a,b,c,d in bounds], dtype=float)
            if issue.startswith("shifted_"):
                boxes[["shifted_icon", "shifted_pair", "shifted_title"].index(issue), :, 0] += 44
            if issue == "bad_box":
                boxes[0, 0, 1] = np.nan
            return SimpleNamespace(txts=tokens, scores=scores, boxes=boxes)
        return _read({88: "RE" if issue == "no_rec" else "REC",
                      520: "让哪位罪人靠近？" if issue == "different_title" else title,
                      328: "暴食/傲慢有利" if issue == "bad_pair" else heading}.get(width, ""))

    monkeypatch.setattr(ocr, "run", recognize)
    clocks = iter([1434, {"still": 1434, "reversed": 1433, "missing_clock": None}.get(issue, 1446)])
    monkeypatch.setattr(Events, "intro_clock", staticmethod(lambda _: next(clocks)))
    one, two = Events.check_question(frame), Events.check_question(frame.copy())
    if issue in ("ok", "still", "reversed"):
        assert one == (title, heading, 1434)
        assert Events.question_advanced(one, two) == (issue == "ok")
    else:
        assert two is None


@pytest.mark.parametrize("issue", [
    "ok", "no_rec", "no_timer", "stuck", "reverse", "modal", "price", "weak", "wrong_pair",
    "second_title", "second_pair", "missing_line", "third", "shifted", "portrait", "faded", "nan",
])
def test_request_event_requires_matching_title_pair_and_idle_card(monkeypatch, issue):
    from module.ocr import ocr

    pair, title = "色欲/忧郁有利", "要拜托哪位罪人呢？"
    pixels = np.zeros((1440, 2560), np.uint8)
    pixels[338:378, 1532:2242] = 90 if issue == "faded" else 170
    if issue == "portrait":
        pixels[550:920, 1550:2210] = 140
    boxes = np.array([[[352, 68], [645, 68], [645, 114], [352, 114]],
                      [[260, 163], [585, 163], [585, 201], [260, 201]]], dtype=float)
    if issue == "shifted":
        boxes[1] += 75
    if issue == "nan":
        boxes[1, 1] = np.nan

    def read(patch):
        w = patch.shape[1]
        if w == 860:
            terms = [pair, title]
            if issue in ("modal", "price", "wrong_pair"):
                terms[0] = {"modal": "确认", "price": "消耗狂气", "wrong_pair": "色欲/傲慢有利"}[issue]
            if issue == "missing_line":
                terms.pop()
            if issue == "third":
                terms.insert(0, "其他")
            return SimpleNamespace(txts=terms, scores=[.93 if issue == "weak" else .99]*len(terms), boxes=boxes)
        return _read({110: "RE" if issue == "no_rec" else "REC",
                      520: "要拜托谁呢？" if issue == "second_title" else title,
                      335: "色欲/暴食有利" if issue == "second_pair" else pair}.get(w, ""))

    monkeypatch.setattr(ocr, "run", read)
    clocks = iter([4747, {"stuck": 4747, "reverse": 4745, "no_timer": None}.get(issue, 4763)])
    monkeypatch.setattr(Events, "intro_clock", staticmethod(lambda _: next(clocks)))
    old, new = Events.check_question(pixels), Events.check_question(pixels.copy())
    if issue in ("ok", "stuck", "reverse"):
        assert old == (title, pair, 4747)
        assert Events.question_advanced(old, new) == (issue == "ok")
    else:
        assert new is None


@pytest.mark.parametrize("page", ["bones", "rabbit", "bird"])
@pytest.mark.parametrize("fault", [
    "ok", "still", "reversed", "jump", "wrong_score", "other_column", "weak", "no_title", "partial",
    "price", "other_story", "conflict", "pause", "skip", "unlit", "missing_clock", "old_result", "teaching",
    "wrong_threshold", "weak_threshold", "wrong_location", "moved_result", "no_digit", "weak_clock",
    "one_stroke", "extra_ink", "missing_boxes", "wrong_holes", "weak_story",
])
def test_printed_result_needs_two_matching_complete_stories(monkeypatch, page, fault):
    from module.ocr import ocr

    failed, bird = page == "rabbit", page == "bird"
    a = np.zeros((1440, 2560), dtype=np.uint8)
    a[207:504, 1450:2310] = 90 if fault == "unlit" else 178
    a[741:782, 1990:2110] = 220
    if bird:
        a[800:876, 1577:1597] = a[800:876, 1603:1636] = 99
    else:
        a[799:875, 1592:1612] = a[799:875, 1616:1636] = 99
    a[786:890, 2045:2220] = 51
    if failed:
        a[800:880, 2116:2152] = 44
        a[816:832, 2131:2138] = a[848:865, 2131:2138] = 51
    if fault == "pause":
        a[309:318, 26:50] = 70
    if fault == "skip":
        a[1270:1290, 2201:2225] = 195
    if fault == "no_digit":
        a[788:887, 2046:2210] = 51
    if fault == "other_column":
        a[800:875, 2070:2092] = 80
    if fault == "one_stroke":
        a[799:876, 1577:1612] = 0
    if fault == "extra_ink":
        a[799:875, 1546:1558] = 99
    if fault == "wrong_holes":
        a[816:832, 2131:2138] = 44
        if not failed:
            a[834:852, 2064:2083] = 90
    if fault == "wrong_location":
        a[786:890, 2045:2220] = np.roll(a[786:890, 2045:2220], 23, axis=1)
    if bird and fault not in ("no_digit", "wrong_location"):
        a[797:877, 2091:2128] = a[797:877, 2134:2172] = 199
    elif not failed and fault not in ("no_digit", "wrong_location"):
        a[797:876, 2096:2120] = a[797:876, 2127:2162] = 199

    panel = ["判定值", "结果", "判定失败"] if failed else ["判定值", "结果", "11", "16", "判定成功"]
    if bird:
        panel[2:4] = ["1H", "23"]
    centers = [(134, 44), (619, 44), (366, 270)]
    if not failed:
        centers[2:2] = [(126, 118), (622, 117)]
    if fault == "moved_result":
        centers[-1] = (130, 268)
    if fault == "conflict":
        panel[-1] = "判定成功" if failed else "判定失败"
    if fault == "no_title":
        panel[0] = "购买"
    scores = [.99] * len(panel)
    if not failed:
        scores[2] = .747
    boxes = np.repeat(np.asarray(centers)[:, None, :], 4, axis=1)
    duck = ["似乎有些不太确定。那只本以为是兔子的鸭子逃走了。"]
    bones = ["在骨头碎片之间找到了仿佛在与我沟通的骨头。我无法确定这是否就",
             "是我所寻觅之物。或许我只是随意为那之间的某具白骨赋予了意义。"]
    lines = duck if failed != (fault == "other_story") else bones
    if bird and fault != "other_story":
        lines = ["在罪人默尔索整理栖木的时候，小鸟安静地在收容单元内游荡。",
                 "看来它很喜欢罪人默尔索？", "小鸟将挂在栖木上的项链戴在了罪人身上"]
    if fault == "partial":
        lines[-1] = lines[-1][:-3]
    if fault == "price":
        lines.append("确认消费")
    clock = 1636

    def read(crop):
        if crop.shape[:2] == (356, 722):
            return SimpleNamespace(txts=panel, scores=scores, boxes=None if fault == "missing_boxes" else boxes)
        if crop.shape[:2] == (390, 1184):
            return SimpleNamespace(txts=lines, scores=[.82 if fault == "weak_story" else .99] * len(lines))
        if crop.shape[:2] == (80, 271):
            label = f"00:00:{clock//100:02}:{clock%100:02}"
            return SimpleNamespace(txts=["" if fault == "missing_clock" else label],
                                   scores=[.60 if fault == "weak_clock" else .99])
        if crop.shape[:2] == (128, 147):
            return SimpleNamespace(txts=["13" if fault == "wrong_threshold" else "14" if bird else "11"],
                                   scores=[.90 if fault == "weak_threshold" else .99])
        assert crop.shape[:2] == ((110, 175) if failed else (129, 176))
        return SimpleNamespace(txts=["9" if fault == "wrong_score" else "8" if failed else "23" if bird else "16"],
                               scores=[.90 if fault == "weak" else .99])

    monkeypatch.setattr(ocr, "run", read)
    first = Events.completed_roll(Image.fromarray(a), teaching=fault == "teaching")
    clock += {"still": 0, "reversed": -10, "jump": 401}.get(fault, 13)
    second = Events.completed_roll(Image.fromarray(a), teaching=fault == "teaching")
    if fault == "old_result" and first:
        first = (*first[:3], True)
    if fault == "ok":
        assert first and second and first[:4] == ("14" if bird else "11", "8" if failed else "23" if bird else "16", 1636, False)
    assert bool(first and second and Events.roll_advanced(first, second)) == (fault == "ok")


@pytest.mark.parametrize("issue", ["ok", "different", "shifted", "strong", "weak", "other", "missing"])
def test_moving_hug_clock_needs_both_clean_timestamp_reads(monkeypatch, issue):
    from module.ocr import ocr

    frame = np.full((1440, 2560), 100, np.uint8)
    observed = []
    for stamp, noise, positions in [
        ("00:00:03:95", "140", [(22, 26, 212, 56), (236, 58, 261, 76)]),
        ("00:00:04:27", "0号", [(15, 22, 205, 53), (195, 55, 212, 69)]),
    ]:
        boxes = np.array([[(x, y), (u, y), (u, v), (x, v)] for x, y, u, v in positions])
        if issue == "shifted":
            boxes[1] -= 14

        def read(image):
            if image.shape[1] == 271:
                return SimpleNamespace(txts=(stamp, "141" if issue == "other" else noise), boxes=boxes,
                                       scores=(.97, .93 if issue == "strong" else .71))
            if image.shape[1] == 229:
                text = "00:00:03:00" if issue == "different" else stamp
                return SimpleNamespace(txts=() if issue == "missing" else (text,),
                                       scores=(.94 if issue == "weak" else .97,))
            assert image.shape[1] == 251
            return SimpleNamespace(txts=(stamp,), scores=(.97,))

        monkeypatch.setattr(ocr, "run", read)
        observed.append(Events._hug_clock(frame))
    assert observed == ([395, 427] if issue == "ok" else [None, None])


@pytest.mark.parametrize("fault", [
    "ok", "different", "unknown", "digit", "strong", "shift", "bad_box", "weak", "missing",
    "extra", "weak_again", "other_title", "no_rec", "busy", "frozen", "reset",
])
def test_hug_timer_rechecks_the_entire_clock_without_the_background(monkeypatch, fault):
    from module.ocr import ocr

    title = "应该让谁阅读？" if fault == "other_title" else "让谁来拥抱呢？"
    pair = "暴食/傲慢有利"
    frame = np.zeros((1440, 2560), np.uint8)
    frame[338:378, 1532:2242] = 170
    frame[265:293, 182:368:2] = 220
    if fault == "busy":
        frame[550:920, 1550:2210] = 128
    heading = np.array([[[227, 64], [340, 64], [340, 118], [227, 118]],
                        [[350, 69], [645, 69], [645, 114], [350, 114]],
                        [[298, 161], [546, 164], [546, 203], [298, 200]]])
    boxes = np.array([[[27, 26], [217, 25], [218, 55], [27, 56]],
                      [[244, 62], [259, 63], [258, 75], [243, 73]]], dtype=float)
    if fault == "shift":
        boxes[1] -= 30
    if fault == "bad_box":
        boxes[1, 0, 0] = np.nan
    stamp = "00:00:03:" + {"frozen": "71", "reset": "63"}.get(fault, "95")

    def read(area):
        width = area.shape[1]
        if width == 860:
            return SimpleNamespace(txts=("必业", pair, title), scores=(.54, .98, .99), boxes=heading)
        if width == 271:
            suffix = {"unknown": "购买", "digit": "8"}.get(fault, "号")
            return SimpleNamespace(txts=(stamp, suffix), boxes=boxes,
                                   scores=(.91 if fault == "weak" else .957, .98 if fault == "strong" else .746))
        if width == 251:
            if fault == "extra":
                return SimpleNamespace(txts=(stamp, "号"), scores=(.97, .6))
            return SimpleNamespace(txts=({"different": "00:00:03:94", "missing": "03:95"}.get(fault, stamp),),
                                   scores=(.94 if fault == "weak_again" else .968,))
        return _read({88: "RE" if fault == "no_rec" else "REC", 520: title, 328: pair}[width])

    monkeypatch.setattr(ocr, "run", read)
    assert Events.intro_clock(frame) is None
    current = Events.check_question(frame)
    if fault not in ("ok", "reset", "frozen"):
        assert current is None
    else:
        assert current == (title, pair, int(stamp[-2:]) + 300)
        assert Events.question_advanced((title, pair, 371), current) is (fault == "ok")


@pytest.mark.parametrize("case", [
    "ok", "score16", "early", "one_frame", "other_story", "weak", "confirm", "choice", "covered", "gap",
    "reread", "different_line", "bad_position", "weak_again", "extra_line",
    "new_number", "failed", "old_clock", "jump", "different_timer", "missing_roll", "lit_skip",
    "initial_dark", "still_flashing", "different_event", "no_prior", "reused", "not_result",
    "earlier_flash", "earlier_stale", "earlier_dark", "earlier_different", "earlier_failed", "earlier_jump",
])
def test_unchanged_rabbit_only_shortens_passive_wait(monkeypatch, case):
    from module.ocr import ocr
    from tasks.mirror import mirror

    def image(n):
        frame = np.zeros((1440, 2560), dtype=np.uint8)
        frame[207:504, 1450:2310] = 95 if n == 1 and case == "covered" else 170
        if n == 2 and case == "lit_skip":
            frame[1250:1295, 2200:2270] = 190
        frame[0, 0] = n
        return Image.fromarray(frame)

    frames = [image(i) for i in range(3)]
    waits = []
    initial = 333
    first = {"early": 421, "old_clock": 311}.get(case, 1650)
    second = first + (450 if case == "jump" else 15)

    def take():
        n = 1 if len(waits) <= 3 or case == "reused" else 2
        controller.screenshot = frames[n]
        return controller.screenshot

    def find(name, **kw):
        if name == "event/skip_assets.png":
            return 2264, 1296
        return name == "event/choices_assets.png" and case == "choice" and len(waits) == 3

    def roll(frame):
        n = frame.getpixel((0, 0))
        if case == "missing_roll" and n == 1:
            return None
        score = "16" if case == "score16" else "8" if case == "failed" else "13"
        if case == "new_number" and n == 2:
            score = "16"
        t = (initial, first, second)[n]
        marker = (n == 0 and case != "initial_dark" and not case.startswith("earlier_")) or (
            n == 1 and case == "still_flashing")
        return ("11", score, t + int(case == "different_timer" and n == 2), marker)

    def read(patch):
        if patch.shape[:2] == (85, 750):
            assert case in ("reread", "different_line", "weak_again", "extra_line")
            lines = ["其他故事。" if case == "different_line" else Events.RABBIT_ENDINGS[1]]
            if case == "extra_line":
                lines.append("确认")
            return SimpleNamespace(txts=lines, scores=[.94 if case == "weak_again" else .961] * len(lines))
        assert patch.shape[:2] == (231, 1184)
        if len(texts) == 1 and case in ("reread", "different_line", "bad_position", "weak_again", "extra_line"):
            box = np.array([[[20, 23], [657, 29], [657, 80], [19, 73]]])
            texts.append(True)
            return SimpleNamespace(txts=[Events.RABBIT_ENDINGS[1]], scores=[.94998],
                                   boxes=box+50 if case == "bad_position" else box)
        lines = ["这是只兔子。它那长长的耳朵证实了这点。"]
        if case == "other_story" or (case == "one_frame" and len(texts) == 1):
            lines[0] = "其他故事。"
        if case == "confirm":
            lines.append("确认")
        texts.append(True)
        return SimpleNamespace(txts=lines, scores=[.94 if case == "weak" else .99] * len(lines))

    texts = []
    controller = SimpleNamespace(find_element=find, sleep=waits.append, take_screenshot=take)
    run = object.__new__(mirror.Mirror)
    monkeypatch.setattr(mirror, "auto", controller)
    monkeypatch.setattr(run, "_is_event_skip_button_active", lambda *a: False)
    monkeypatch.setattr(mirror.event_handling, "intro_clock", lambda *a, **kw: first if len(waits) == 3
                        else second + len(waits) - 6)
    monkeypatch.setattr(Events, "completed_roll", staticmethod(roll))
    monkeypatch.setattr(mirror.event_handling, "new_roll_story", lambda *a: False)
    monkeypatch.setattr(mirror.event_handling, "check_result_visible", lambda _: True)
    monkeypatch.setattr(ocr, "run", read)
    story = None if case == "no_prior" else (frames[0], "22" if case == "different_event" else "11")
    if case == "gap":
        story = (image(0).resize((1280, 720)), "11")
    if case.startswith("earlier_"):
        prior = ("10" if case == "earlier_different" else "11", "8" if case == "earlier_failed" else "13",
                 {"earlier_stale": 333, "earlier_jump": 1}.get(case, 320), case != "earlier_dark")
        story = (*story, prior)
    assert run._wait_for_event_transition(300, 1, result=case != "not_result", story=story, allow_hint=False) is None
    assert len(waits) == (6 if case in ("ok", "score16", "reread", "earlier_flash") else 36)


@pytest.mark.parametrize("fault", [
    "ok", "old", "reverse", "dark", "still", "unlit", "skip", "margin", "number", "no_title",
    "unrelated", "different", "weak", "extra", "wrong_place", "jump", "bad_timer", "weak_threshold", "mismatch",
])
def test_needle_award_needs_an_exact_new_receipt_and_two_live_results(monkeypatch, fault):
    from module.ocr import ocr

    def make(n):
        a = np.zeros((1440, 2560), np.uint8)
        a[207:504,1450:2310] = 100 if fault == "unlit" else 170
        if fault == "skip":
            a[1270,2200] = 105
        if fault == "margin":
            a[315,35] = 255
        a[0,0] = n
        return Image.fromarray(a)

    def roll(image):
        i = image.getpixel((0,0))
        if i == 2 and fault == "bad_timer":
            return None
        return ("14", "18" if i==2 and fault=="different" else "16",
                2350 if i==1 or fault=="still" else 2470 if fault=="jump" else 2360,
                i == 1 and fault != "dark")

    def read(roi):
        if roi.shape == (128,147):
            return SimpleNamespace(txts=("13" if fault=="number" else "14",),
                                   scores=(.93 if fault=="weak_threshold" else .99,))
        if roi.shape == (129,176):
            return _read("15" if fault == "mismatch" else "16")
        assert roi.shape == (370,1184)
        words = ["获得E.G.O饰品脏污的针与线！"]
        if fault == "unrelated":
            words[0] = "获得E.G.O饰品锐利的针与线！"
        if fault == "no_title":
            words[0] = "脏污的针与线！"
        if fault == "extra":
            words.append("是否继续")
        return SimpleNamespace(txts=words, boxes=[[(253, 95 if fault=="wrong_place" else 50)]*4],
                               scores=[.94 if fault=="weak" else .99]*len(words))

    monkeypatch.setattr(Events, "completed_roll", staticmethod(roll))
    monkeypatch.setattr(ocr, "run", read)
    a, b = make(1), make(2)
    if fault == "reverse":
        a, b = b, a
    if fault == "old":
        b = a
    assert Events.needle_award_advanced(a, b, 2000) == (fault == "ok")
    assert not Events.needle_award_advanced(a, b, 2350)


@pytest.mark.parametrize("fault", [
    "ok", "expired", "pending", "continue", "choice", "other_floor", "no_story", "interrupted", "early", "missing_pair",
])
def test_needle_award_reentry_requires_a_recent_story_and_consumes_it_once(monkeypatch, fault):
    from tasks.mirror import mirror

    run = object.__new__(mirror.Mirror)
    run.floor, run.progress_heartbeat, run.defense_for_solo = 2, None, False
    run.event_total_time, run.event_times = 0., 0
    if fault != "no_story":
        run._pending_needle_award = (3 if fault=="other_floor" else 2, 1200,
                                     mirror.time.monotonic() - (190 if fault == "expired" else 130))
    samples, inputs = [], []

    def capture():
        samples.append(None)
        controller.screenshot = Image.new("L", (8,8), len(samples))
        return True

    def find(name, **kw):
        if name == "event/skip_assets.png":
            return (2264,1296)
        if name == "event/choices_assets.png":
            return fault=="choice" and len(samples)==25
        if name == "mirror/road_in_mir/legend_assets.png":
            return len(samples) in (28,56)
        return False

    controller = SimpleNamespace(find_element=find, click_element=lambda *a, **kw: False,
                                 mouse_to_blank=lambda **kw: None,
                                 mouse_click_blank=lambda **kw: inputs.append((len(samples),kw)))
    monkeypatch.setattr(mirror, "auto", controller)
    monkeypatch.setattr(mirror, "retry", capture)
    monkeypatch.setattr(mirror.cfg, "set_win_size", 1440)
    monkeypatch.setattr(run, "_is_event_skip_button_active", lambda *_: False)
    monkeypatch.setattr(mirror.event_handling, "pending_sinner_check", lambda _: fault=="pending")
    monkeypatch.setattr(mirror.event_handling, "check_continue_visible", lambda _: fault=="continue")
    monkeypatch.setattr(mirror.event_handling, "check_question", lambda _: None)
    monkeypatch.setattr(Events, "needle_award_advanced", staticmethod(
        lambda a,b,clock: fault!="missing_pair" and clock==1200 and a is not b))
    if fault in ("interrupted", "early"):
        intervening = 25 if fault == "interrupted" else 3
        controller.click_element = lambda name, **kw: name=="event/proceed_assets.png" and len(samples)==intervening
    run.event_handling()
    run.event_handling()
    assert inputs == ([(25, {"coordinate": (35,315), "times": 1})] if fault=="ok" else [])


@pytest.mark.parametrize("fault", [
    "ok", "still", "earlier", "no_clock", "other", "weak_pair", "weak_title", "dialog", "q_wide",
    "other_icon", "letter", "no_icon", "bad_box", "no_boxes", "moved", "wrong_pair", "weak_crop",
    "wrong_title", "weak_ink", "active", "covered", "occupied", "price", "extra", "margin",
])
def test_gloom_choice_verifies_the_split_icon_without_dropping_text(monkeypatch, fault):
    import cv2

    from module.ocr import ocr

    name, pair = "该如何抉择？", "忧郁/怠情有利"
    frame = np.zeros((1440, 2560), np.uint8)
    frame[207:504, 1450:2310] = 90 if fault == "covered" else 172
    frame[365:400, 1820:1880] = 35
    for center in (1698, 1758):
        if fault != "no_icon" or center != 1698:
            cv2.circle(frame, (center, 299), 24, 32, 3)
    if fault == "active":
        frame[1260:1320, 2140:2330] = 140
    if fault == "occupied":
        frame[620:790, 1550:2140] = 130
    if fault == "margin":
        frame[310:334, 30:62] = 121
    words = [dict(other_icon="O", price="购买").get(fault, "Q"), pair, name]
    if fault == "other":
        words[1] = "忧郁/暴食有利"
    if fault == "extra":
        words.append("其他")
    boxes = np.array([[[229,71],[293,71],[293,111],[229,111]],
                      [[350,70],[645,70],[645,116],[350,116]],
                      [[317,161],[530,161],[530,204],[317,204]]], dtype=float)
    if fault == "q_wide":
        boxes[0,1:3,0] += 61
    if fault == "bad_box":
        boxes[0,0,0] = np.nan
    if fault == "moved":
        boxes[2,:,1] += 22
    scores = [.99 if fault == "letter" else .72, .89 if fault == "weak_pair" else .928,
              .84 if fault == "weak_title" else .864]
    if fault == "extra":
        scores.append(.97)

    def read(crop):
        shape = crop.shape[:2]
        if shape == (297, 860):
            return SimpleNamespace(txts=words, scores=scores, boxes=None if fault=="no_boxes" else boxes)
        if shape == (108, 322):
            texts = ["忧郁/暴食有利" if fault=="wrong_pair" else pair]
            if fault == "dialog":
                texts.append("确认")
            return SimpleNamespace(txts=texts, scores=[.89 if fault=="weak_crop" else .925]*len(texts))
        assert shape == (109, 650) and set(np.unique(crop)) == {0, 255}
        return SimpleNamespace(txts=["该如何快择？" if fault=="wrong_title" else name],
                               scores=[.94 if fault=="weak_ink" else .954])

    stamps = iter((1407, {"still":1407, "earlier":1391, "no_clock":None}.get(fault,1420)))
    monkeypatch.setattr(ocr, "run", read)
    monkeypatch.setattr(Events, "intro_clock", staticmethod(lambda _: next(stamps)))
    a,b = (Events.check_question(Image.fromarray(frame.copy())) for _ in range(2))
    if fault in ("ok", "still", "earlier", "no_clock"):
        assert a == (name,pair,1407)
        if fault == "no_clock":
            assert b is None
        else:
            assert b and Events.question_advanced(a,b) == (fault == "ok")
            assert not Events.question_advanced(a,a)
    else:
        assert a is None and b is None


@pytest.mark.parametrize("case", [
    "matched", "old_marker", "early", "expired", "jump", "reused", "pending",
    "no_prior", "mixed_prior", "stale_prior", "jump_prior", "wrong_prior", "rabbit",
    "timer", "flashing", "missing_after", "mixed_after", "other_score", "other_roll", "not_result",
])
def test_complete_bone_ending_can_only_shorten_the_passive_wait(monkeypatch, case):
    """F3 retained the same fully printed 11 < 16 ending from REC 06:27 to 21:06."""
    from tasks.event.event_handling import _PrintedRoll
    from tasks.mirror import mirror

    frames = [Image.new("L", (2560, 1440), color=i) for i in range(3)]
    waits = []
    first = {"early": 826, "expired": 2128}.get(case, 2084)
    second = first + (101 if case == "jump" else 22)
    prior = _PrintedRoll("11", "13" if case == "wrong_prior" else "16",
                         {"stale_prior": 627, "jump_prior": 526}.get(case, 610), False)
    if case == "no_prior":
        prior = None
    elif case == "mixed_prior":
        prior = tuple(prior)

    def take():
        ctrl.screenshot = frames[1 if len(waits) <= 3 or case == "reused" else 2]
        return ctrl.screenshot

    def find(name, **kw):
        if name == "event/skip_assets.png":
            return 2264, 1296
        return name == "event/choices_assets.png" and case == "pending" and len(waits) == 3

    def roll(f):
        i = f.getpixel((0, 0))
        if case == "missing_after" and i == 2:
            return None
        stamp = (627, first, second)[i] + int(case == "timer" and i == 1)
        marker = case == "old_marker" and i == 0 or case == "flashing" and i == 2
        data = _PrintedRoll("11", "8" if case == "other_score" and i == 2 else "16", stamp, marker)
        return tuple(data) if case == "rabbit" or case == "mixed_after" and i == 1 else data

    ctrl = SimpleNamespace(find_element=find, sleep=waits.append, take_screenshot=take)
    run = object.__new__(mirror.Mirror)
    monkeypatch.setattr(mirror, "auto", ctrl)
    monkeypatch.setattr(run, "_is_event_skip_button_active", lambda *a: False)
    monkeypatch.setattr(mirror.event_handling, "intro_clock", lambda *a, **kw: first if len(waits) == 3
                        else second + len(waits) - 6)
    monkeypatch.setattr(Events, "completed_roll", staticmethod(roll))
    monkeypatch.setattr(mirror.event_handling, "new_roll_story", lambda *a: False)
    monkeypatch.setattr(mirror.event_handling, "check_result_visible", lambda _: True)
    story = frames[0], "14" if case == "other_roll" else "11", prior
    assert run._wait_for_event_transition(700, 1, result=case != "not_result", story=story, allow_hint=False) is None
    assert waits == [1.5] * (6 if case == "matched" else 36)
