import re

import numpy as np

from module.automation import TextMatchResult, auto
from module.config import cfg, theme_list
from module.decorator.decorator import begin_and_finish_time_log
from module.logger import log
from tasks.base.back_init_menu import back_init_menu
from tasks.mirror.pack_rewards import read_pack_rewards
from utils.path_manager import path_manager


def _pack_title_box(pack, height: int) -> tuple[int, int, int, int]:
    # The marker is the magnifier. WARNING and CHAIN BATTLE badges sit above the title.
    x, y = pack
    s = height / 1440
    return (max(0, round(x - 287 * s)), max(0, round(y + 421 * s)),
            min(round(x + 112 * s), round(2560 * s)), min(round(y + 584 * s), height))


def _pack_keyword(lines, weights):
    """Match configured keys in order, within a single OCR line."""
    normalized = [str(line).replace(" ", "").lower() for line in lines]
    for key, weight in weights.items():
        token = key.replace(" ", "").lower()
        if token and any(token in line for line in normalized):
            return key, weight
    return None


def _spring_pack(lines, weights):
    # The Chinese rerun card retains its full English subtitle, sometimes
    # split across lines. Neither "Spring" nor the BokGak badge identifies it.
    if not re.search(r"(?<![a-z])spring\s*cultivation(?![a-z])", " ".join(lines), re.I):
        return None
    for key in ("切磋琢春", "琢春", "切琢"):
        if key in weights:
            return "切磋琢春", weights[key]
    return None


def _blade_card(lines) -> bool:
    """Accept only one complete Chinese title, ignoring Latin WARNING logos."""
    if not isinstance(lines, (list, tuple)):
        return False
    titles = [str(line).strip() for line in lines if re.search(r"[一-鿿]", str(line))]
    return len(titles) == 1 and re.fullmatch(r"[刀办历刃力方]与作品", titles[0]) is not None


def _farm_warp_title(lines: list[str]) -> str | None:
    """The same F5 page can show both WARP editions with the same configuration key."""
    titles = [line.strip() for line in lines if re.search(r"[一-鿿]", line)]
    if len(titles) != 1 or not re.fullmatch(r"WARP快车谋杀案(复刻)?", titles[0]):
        return None
    if not any(line.replace(" ", "").upper().endswith("EXPRESS") for line in lines):
        return None
    # Require the printed rerun label and the independent badge to agree.
    if titles[0].endswith("复刻") != any(line.strip() == "BokGak" for line in lines):
        return None
    return titles[0]


def _time_edition(lines: list[str]) -> str | None:
    """The original and rerun share a keyword. Require both the title and logo from one card."""
    parts = [line.replace(" ", "") for line in lines]
    titles = [s for s in parts if re.search(r"[一-鿿]", s)]
    if len(titles) != 1 or titles[0] not in ("时间杀人时间", "时间杀人时间复刻"):
        return None
    # These two observed logos split TIME KILLING TIME into two OCR lines.
    logo = parts[:-1]
    if titles[0].endswith("复刻") and logo[:1] == ["BokGak"]:
        logo = logo[1:]
    elif titles[0].endswith("复刻"):
        return None
    if len(logo) != 2 or not re.fullmatch(r"TIM[EK]KIL{1,2}INGTI[ZM]E", "".join(logo)):
        return None
    return titles[0]


def _farm_history_title(lines: list[str], match: tuple[str, int], keep_edition: bool) -> tuple[str, int]:
    """Avoid charging 漫溢的暴食 for the separate 暴食重临 wipe history."""
    if keep_edition and match == ("暴食", -3):
        titles = [s.strip() for s in lines if re.search(r"[一-鿿]", s)]
        if len(titles) == 1 and titles[0] in ("漫溢的暴食", "暴食重临"):
            return titles[0], match[1]
    return match


def _read_zh_farm_pack(pack, crop, weights, unknown_weight, keep_edition: bool = False,
                       time_titles: dict[int, str] | None = None, index: int = 0):
    """Retry an unmatched card on its title band, keeping logo clues if both reads miss."""
    lines = auto.find_text_element("", my_crop=crop, only_text=True) or []
    if match := _pack_keyword(lines, weights) or _spring_pack(lines, weights):
        if keep_edition and match[0] == "谋杀" and (title := _farm_warp_title(lines)):
            return title, match[1]
        if (keep_edition and time_titles is not None and match == ("时间杀人", -5)
                and (title := _time_edition(lines))):
            time_titles[index] = title
        return _farm_history_title(lines, match, keep_edition)
    try:
        # Two WARNING logos can push the last glyph past the raw 24-character fallback.
        # Reuse the existing title read before truncation. A direct match takes priority.
        band = []
        blade = _blade_card(lines)
        box = _pack_title_box(pack, cfg.set_win_size)
        if blade or (keep_edition and weights.get("暴食") == -3):
            result = auto.find_language_text(weights, {}, box, lines_out=band)
        else:
            result = auto.find_language_text(weights, {}, box)
        if isinstance(result, TextMatchResult):
            return _farm_history_title(band, (result.text, result.value), keep_edition)
        if blade and _blade_card(band):
            for key, weight in weights.items():
                if key in ("刀与作", "刀与作品"):
                    return "刀与作品", weight
    except Exception as exc:
        log.debug(f"卡包标题补读失败: {exc}")
    return " ".join(lines)[:24] or "unknown", unknown_weight


def _pack_title(lines) -> str:
    if not isinstance(lines, (list, tuple)):
        return ""
    tokens = [str(t).strip(' .…"“”！!') for t in lines]
    # Keep the full Chinese title, including a railway number. The English
    # logo is often in the same crop and can itself match a different pack.
    chinese = [t for t in tokens if len(re.findall(r"[一-鿿]", t)) >= 2
               and not any(k in t for k in ("长线战斗", "已持有", "选择主题卡包"))]
    if chinese:
        # The dark title on the flat card often turns 刀 into 办 or 历.
        title = re.sub(r"^[办历刃]与作品", "刀与作品", chinese[-1][:48])
        # A stripe on the angled F12 card reads as a leading dot. Keep
        # punctuation in every other title, including actual separators.
        if title == "·插翅虎":
            return "插翅虎"
        return "血腥味" if title.lstrip("·") == "血腥味" else title
    latin = " ".join(t for t in tokens if len(t) > 1 and t.upper() not in ("WARNING", "OWNED"))
    if "BATTLE" in latin.upper() or "CHAIN" in latin.upper():
        return ""
    # The translated UI retains these English Line 6 subtitles. The striped
    # background often corrupts only the "Line 6" prefix.
    subtitle = re.fullmatch(r"(?:m?[lf]i[nmh]e[a-z0-9]{0,2})?(tarnishing|recollection)", latin.replace(" ", ""), re.I)
    if subtitle:
        return f"Line 6 - {subtitle[1].capitalize()}"
    return latin[:48] if len(re.findall("[A-Za-z]", latin)) >= 4 else ""


def _read_infinity_title(lines, pack):
    title = _pack_title(lines)
    clipped = {"血味": "血腥味", "仲春夜之梦": "仲春夜之梦2"}.get(title)
    rail_fragment = title in {"RO号ND", "ROUN线", "R号线", "RO号线", "RS号线", "R7号线"}
    blade = title in {"力与作品", "方与作品"} and _blade_card(lines)
    if path_manager.current_language != "zh_cn":
        return title
    if not (clipped or rail_fragment or blade) and re.search(r"[一-鿿]|line", title, re.I):
        return title
    # On flat cards the name is higher. A logo and the LV marker can
    # otherwise hide the railway number and be scored as an unknown pack.
    scale = cfg.set_win_size / 1440
    lane = round((pack[0] / scale - 543) / 421)
    if not 0 <= lane < 5 or abs(pack[0] / scale - (543 + 421 * lane)) > 20:
        return title
    cx = 443 + 421 * lane
    if rail_fragment:
        # The flat Line 5 card overlaps ROUND at y=890. A fragment only
        # warrants a title-band read on this card, never a railway decision.
        box = tuple(round(v * scale) for v in (cx-188, 890, cx+183, 1004))
        names = auto.find_text_element("", my_crop=box, only_text=True) or []
        return "5号线" if len(names) == 1 and str(names[0]).strip() == "5号线" else title
    if clipped or blade:
        # A narrow, taller crop recovered the middle glyph on the F12 flat card.
        box = tuple(round(v * scale) for v in (cx - 169, 886, cx + 169, 1031))
        names = auto.find_text_element("", my_crop=box, only_text=True)
        if blade:
            return "刀与作品" if _blade_card(names) else title
        return clipped if _pack_title(names) == clipped else title
    box = tuple(round(v * scale) for v in (cx - 185, 890, cx + 187, 1004))
    alt = _pack_title(auto.find_text_element("", my_crop=box, only_text=True))
    if re.search(r"[一-鿿]|line", alt, re.I):
        return alt
    return title


def _verify_warp_title(title: str, lines: list[str], pack: tuple, frame: object) -> str:
    """The first letter can clip on the outer cards. Never infer a rerun from a fragment."""
    if (not re.fullmatch(r"[IVN]ARP快车谋杀案(复刻)?", title)
            or [line.strip() for line in lines if re.search(r"[一-鿿]", line)] != [title]
            or cfg.set_win_size != 1440 or frame is not auto.screenshot or getattr(frame, "size", None) != (2560, 1440)):
        return title
    # Observed magnifier centres at 1440p. The angled right card leans
    # left, so its title is displaced by 141px instead of 101px.
    x, y = pack
    if abs(x-544) <= 2 and abs(y-450) <= 3:
        center = 443
    elif abs(x-2171) <= 2 and abs(y-460) <= 3:
        center = 2030
    else:
        return title
    band = (center-207, 882, center+207, 978)
    full = auto.find_text_element("", my_crop=band, only_text=True)
    expected = "W" + title[1:]
    return expected if frame is auto.screenshot and full == [expected] else title


def _read_infinity_pack(pack, zh, en, unknown_weight):
    """The configured weight and the full title must describe the same card."""
    crop = _pack_title_box(pack, cfg.set_win_size)
    language = path_manager.current_language
    frame = getattr(auto, "screenshot", None)
    if language in ("zh_cn", "en"):
        lines = auto.find_text_element("", my_crop=crop, only_text=True) or []
        match = _pack_keyword(lines, zh if language == "zh_cn" else en)
    else:
        # Preserve language discovery and the English-logo guard on first use.
        result = auto.find_language_text(zh, en, crop)
        match = (result.text, result.value) if isinstance(result, TextMatchResult) else None
        lines = auto.find_text_element("", my_crop=crop, only_text=True) or []
    if not match and path_manager.current_language == "zh_cn":
        spring = _spring_pack(lines, zh)
        if spring:
            return spring
    name, weight = match or ("unknown", unknown_weight)
    try:
        title = _read_infinity_title(lines, pack)
        if language == "zh_cn" and name in ("谋杀", "unknown"):
            try:
                title = _verify_warp_title(title, lines, pack, frame)
            except (OSError, RuntimeError, ValueError, TypeError, AttributeError) as exc:
                log.debug(f"WARP 标题补读失败，保留原读数 {exc}")
        if title and name == "unknown":
            weight = next((value for key, value in zh.items() if key and key in title), weight)
        if title and (name == "unknown" or name in title.lower()):
            name = title
    except Exception as exc:
        log.debug(f"卡包标题补读失败: {exc}")
    return name, weight


def _refresh_count(lines) -> int | None:
    if not isinstance(lines, (list, tuple)):
        return None
    label = "".join(map(str, lines)).replace(" ", "")
    match = re.search(r"(?:刷新|refresh)([0-5])/([1-5])$", label, re.I)
    if match and int(match[1]) <= int(match[2]):
        return int(match[1])
    return None


def _early_refresh_count(screenshot, pos, *, full_farm=False) -> int | None:
    """Read only the counter beside the matched refresh icon on this offer page."""
    if screenshot is None or not pos:
        return None
    try:
        from module.ocr import ocr

        width, height = screenshot.size
        scale = height / 1440
        if (scale <= 0 or abs(width - 2560 * scale) > 2
                or abs(pos[0] - 2048 * scale) > 32 * scale or abs(pos[1] - 94 * scale) > 24 * scale):
            return None
        box = tuple(round(i * scale) for i in (2090, 43, 2334, 143))
        result = ocr.run(screenshot.crop(box))
        if (len(result.txts) == len(result.scores) == 2 and all(.98 <= s <= 1 for s in result.scores)
                and result.txts[0] == "刷新" and re.fullmatch(r"[0-5]/[35]", result.txts[1])):
            if full_farm and result.txts[1] != "3/3":
                return None
            return _refresh_count(result.txts)
    except Exception as exc:
        log.debug(f"前五层卡包刷新次数不可读: {exc}")
    return None


def _is_refresh_button_active(screenshot, pos, scale: float) -> bool:
    """检查卡包刷新按钮区域是否为亮白可点状态（灰显不可点返回 False）。"""
    if screenshot is None or pos is None:
        return True
    try:
        arr = np.asarray(screenshot)
        if arr.ndim < 2 or arr.size == 0:
            return True
        h, w = arr.shape[:2]
        cx, cy = int(round(pos[0])), int(round(pos[1]))
        half_w = max(24, int(round(130 * scale)))
        half_h = max(12, int(round(26 * scale)))
        x1, x2 = max(0, cx - half_w), min(w, cx + half_w)
        y1, y2 = max(0, cy - half_h), min(h, cy + half_h)
        if x2 <= x1 or y2 <= y1:
            return True
        crop = arr[y1:y2, x1:x2]
        return float(np.percentile(crop, 95)) >= 80.0 and float(crop.max()) >= 100.0
    except Exception:
        return True


def get_theme_pack_difficulty():
    if auto.find_element("mirror/theme_pack/normal_assets.png", take_screenshot=True):
        return "normal"
    if auto.find_element("mirror/theme_pack/hard_assets.png"):
        return "hard"


def switch_theme_pack_difficulty(hard_mode=False):
    target = "hard" if hard_mode else "normal"
    current = get_theme_pack_difficulty()
    if current is None:
        log.info("无法确认当前镜牢主题包难度，继续选择主题包")
        return
    if current == target:
        return
    if not auto.click_element(f"mirror/theme_pack/{current}_assets.png"):
        log.info("无法确认当前镜牢主题包难度，继续选择主题包")
        return
    auto.sleep(2)  # 等待难度切换动画结束及主题包重新加载
    switched = get_theme_pack_difficulty()
    log.info(f"镜牢主题包难度切换{'成功' if switched == target else '失败'}: {current} -> {switched}")


@begin_and_finish_time_log(task_name="选择镜牢主题包")
# 选择镜牢主题包
def select_theme_pack(
    hard_mode=False,
    floor=None,
    team_num=None,
    use_custom_theme_pack_weight=False,
    expert_advisor=None,
    secondary_reward_system=None,
    *,
    managed_endless=False,
):
    loop_count = 30
    auto.model = "clam"
    scale = cfg.set_win_size / 1080
    if path_manager.current_language == "zh_cn":
        theme_pack_list_zh = theme_list.get_effective_theme_pack_list(
            hard_mode, "zh_cn", team_num, use_custom_theme_pack_weight
        )
        theme_pack_list_en = {}
    elif path_manager.current_language == "en":
        theme_pack_list_zh = {}
        theme_pack_list_en = theme_list.get_effective_theme_pack_list(
            hard_mode, "en", team_num, use_custom_theme_pack_weight
        )
    else:
        theme_pack_list_zh = theme_list.get_effective_theme_pack_list(
            hard_mode, "zh_cn", team_num, use_custom_theme_pack_weight
        )
        theme_pack_list_en = theme_list.get_effective_theme_pack_list(
            hard_mode, "en", team_num, use_custom_theme_pack_weight
        )
    # 游戏更新后新增的主题包尚未收录时的兜底权重，取自「未知 / unknown」配置项
    unknown_weight = int(theme_pack_list_zh.get("未知", theme_pack_list_en.get("unknown", -5)))
    refresh_times = 3
    infinity = bool(hard_mode and (floor or 0) >= 6)
    refresh_checked = False
    early = (
        managed_endless and hard_mode and 1 <= (floor or 0) <= 5
        and path_manager.current_language == "zh_cn"
        and getattr(expert_advisor, "is_enabled", False)
        and not getattr(expert_advisor, "dual_farm", False)
        and not getattr(expert_advisor, "hollow_farm", False)
        and (getattr(expert_advisor, "archetype", None), secondary_reward_system)
        in (("bleed", "charge"), ("charge", "tremor"))
        and getattr(expert_advisor, "secondary_archetype", None) == secondary_reward_system
        and not (floor == 5 and (cfg.select_event_pack or cfg.skip_event_pack))
    )
    rechecked = False
    if auto.find_element("mirror/road_in_mir/legend_assets.png", take_screenshot=True):
        return
    def _commit_pack_pick(pack_pos, chosen_name: str, note: str) -> None:
        auto.mouse_drag_down(pack_pos[0], pack_pos[1])
        log.debug(f"选择卡包: {pack_pos}")
        auto.sleep(3)
        still_on_pack = bool(auto.find_element("mirror/theme_pack/feature_theme_pack_assets.png", take_screenshot=True))
        if still_on_pack:
            retry_y = min(cfg.set_win_size - 80, pack_pos[1] + int(40 * scale))
            auto.mouse_drag_down(pack_pos[0], retry_y)
            log.debug(f"主题卡包拖拽未离开选择页，二次重试: {(pack_pos[0], retry_y)}")
            auto.sleep(2.5)
            still_on_pack = bool(
                auto.find_element("mirror/theme_pack/feature_theme_pack_assets.png", take_screenshot=True)
            )
        if expert_advisor is not None and hasattr(expert_advisor, "record_action_verification"):
            expert_advisor.record_action_verification(
                floor=floor or 1,
                stage="theme_pack",
                action=chosen_name,
                verified=not still_on_pack,
                screenshot=auto.screenshot,
            )
        log.info(note)

    while True:
        auto.check_stop()
        # 自动截图
        if auto.take_screenshot() is None:
            continue

        try:
            if floor == 5 and cfg.select_event_pack:
                if all_theme_pack := auto.find_element(
                    "mirror/theme_pack/theme_pack_features.png",
                    find_type="image_with_multiple_targets",
                ):
                    all_theme_pack.sort(key=lambda pos: (pos[0], pos[1]))
                    _commit_pack_pick(all_theme_pack[0], "event_pack", "此次主题包选择了最左边的（活动）卡包")
                    return
            weight_list = []
            pack_name = []
            all_theme_pack = auto.find_element(
                "mirror/theme_pack/theme_pack_features.png",
                find_type="image_with_multiple_targets",
                take_screenshot=not infinity,
            )
            if infinity and all_theme_pack and len(all_theme_pack) < 5:
                # A partially revealed row still needs the later frame.
                all_theme_pack = auto.find_element(
                    "mirror/theme_pack/theme_pack_features.png",
                    find_type="image_with_multiple_targets",
                    take_screenshot=True,
                )
            if early and len(all_theme_pack or []) != 5:
                # Avoid spending a refresh on an empty or partially revealed row.
                loop_count -= 1
                if loop_count < 0:
                    log.warning("前五层卡包未显示完整，交回场景识别")
                    return
                continue
            if infinity and not all_theme_pack:
                # The cards can still be sliding into place. Never spend a
                # refresh before we have seen the offers on this page.
                loop_count -= 1
                if loop_count < 0:
                    back_init_menu()
                    return
                if loop_count < 20:
                    auto.model = "aggressive" if loop_count < 10 else "normal"
                continue
            if all_theme_pack:
                all_theme_pack.sort(key=lambda pos: (pos[0], pos[1]))
                if floor == 5 and cfg.skip_event_pack:
                    all_theme_pack.pop(0)  # 删除最左边的卡包
                time_titles = {}
                for pack in all_theme_pack:
                    if infinity:
                        name, weight = _read_infinity_pack(pack, theme_pack_list_zh, theme_pack_list_en, unknown_weight)
                        pack_name.append(name)
                        weight_list.append(weight)
                        continue
                    top_left = (
                        max(pack[0] - 210 * scale, 0),
                        max(pack[1] - 60 * scale, 0),
                    )
                    bottom_right = (
                        min(pack[0] + 60 * scale, cfg.set_win_size * 16 / 9),
                        min(pack[1] + 390 * scale, cfg.set_win_size),
                    )
                    crop = (top_left[0], top_left[1], bottom_right[0], bottom_right[1])
                    if hard_mode and 1 <= (floor or 0) <= 5 and path_manager.current_language == "zh_cn":
                        keep_edition = (floor == 5 and getattr(expert_advisor, "dual_farm", False) is True
                                        and not getattr(expert_advisor, "hollow_farm", False))
                        name, weight = _read_zh_farm_pack(pack, crop, theme_pack_list_zh, unknown_weight,
                                                         keep_edition, time_titles, len(pack_name))
                        pack_name.append(name)
                        weight_list.append(weight)
                        continue
                    result = auto.find_language_text(theme_pack_list_zh, theme_pack_list_en, crop)
                    if isinstance(result, TextMatchResult):
                        theme_pack_weight = result.value
                        theme_pack_name = result.text
                    else:
                        theme_pack_weight = unknown_weight
                        theme_pack_name = "unknown"
                    if theme_pack_name == "unknown":
                        try:
                            raw_lines = auto.find_text_element("", my_crop=crop, only_text=True)
                            theme_pack_name = " ".join(raw_lines or [])[:24] or "unknown"
                        except Exception as exc:
                            log.debug(f"卡包标题补读失败: {exc}")

                    weight_list.append(theme_pack_weight)  # 采用最大值的形式，权重越大，优先级越高
                    pack_name.append(theme_pack_name)

                skip_legacy_pick = False
                refresh_pos = auto.find_element("mirror/theme_pack/refresh_assets.png")
                if early and refresh_times > 0:
                    visible = _early_refresh_count(auto.screenshot, refresh_pos)
                    # Only the opening page can establish the budget. A missing
                    # or stale receipt gets one fresh frame, never a second click.
                    if visible is None or (refresh_checked and visible > refresh_times):
                        if not rechecked:
                            rechecked = True
                            continue
                        log.info("卡包刷新余量未确认，停止刷新并按当前页面选包")
                        refresh_times = 0
                    else:
                        refresh_times = visible
                        refresh_checked = True
                        rechecked = False
                if infinity and refresh_pos and not refresh_checked:
                    refresh_checked = True
                    box = tuple(round(i * cfg.set_win_size / 1440) for i in (1992, 43, 2334, 143))
                    try:
                        visible = _refresh_count(auto.find_text_element("", my_crop=box, only_text=True))
                        if visible is not None:
                            refresh_times = visible
                    except Exception as exc:
                        log.debug(f"主题包刷新次数不可读，沿用原有上限: {exc}")
                effective_refreshes = (
                    max(0, refresh_times)
                    if (refresh_times > 0 and _is_refresh_button_active(auto.screenshot, refresh_pos, scale))
                    else 0
                )
                if effective_refreshes == 0:
                    refresh_times = 0
                if expert_advisor is not None and expert_advisor.is_enabled and pack_name:
                    rewards = []
                    if infinity or (hard_mode and secondary_reward_system in ("charge", "tremor")
                                    and getattr(expert_advisor, "secondary_archetype", None) == secondary_reward_system):
                        try:
                            rewards = read_pack_rewards(auto.screenshot, all_theme_pack)
                        except Exception as exc:
                            log.debug(f"卡包奖励栏不可读，保留原有排序: {exc}")
                    paired_time = (len(time_titles) == 2 and len(pack_name) == 5
                                   and set(time_titles.values()) == {"时间杀人时间", "时间杀人时间复刻"}
                                   and sum("时间杀人" in n for n in pack_name) == 2)
                    if paired_time:
                        for idx, title in time_titles.items():
                            pack_name[idx] = title
                    opening_roll = (
                        floor == 1 and hard_mode and getattr(expert_advisor, "noir_dyehouse", False) is True
                        and any(name in ("当贯", "当贯之物") for name in pack_name)
                        and ((early and refresh_checked and effective_refreshes == 5)
                             or (getattr(expert_advisor, "dual_farm", False) is True and effective_refreshes == 3
                                 and _early_refresh_count(auto.screenshot, refresh_pos, full_farm=True) == 3))
                    )
                    expert_choice = expert_advisor.choose_theme_pack(
                        floor=floor or 1,
                        hard_mode=bool(hard_mode),
                        pack_names=pack_name,
                        legacy_weights=weight_list,
                        refreshes_left=effective_refreshes,
                        preferred_threshold=int(theme_list.preferred_thresholds),
                        screenshot=auto.screenshot,
                        pack_rewards=rewards,
                        secondary_reward_system=secondary_reward_system,
                        **({"opening_roll": True} if opening_roll else {}),
                        **({"paired_time": True} if paired_time else {}),
                    )
                    if expert_choice is not None:
                        best_idx, should_refresh = expert_choice
                        if not should_refresh:
                            _commit_pack_pick(
                                all_theme_pack[best_idx],
                                pack_name[best_idx],
                                f"Rust 专家选定卡包：{pack_name[best_idx]}",
                            )
                            return
                        log.info("Rust 专家判定当前卡包全劣且剩余可刷新，准备刷新主题卡包")
                        skip_legacy_pick = True

                # 选择权重最大的主题包
                max_weight = max(weight_list)
                log.debug(f"当前主题包权重列表：{list(zip(pack_name, weight_list))}")
                # 如果存在权重最大值大于等于优选阈值的主题包，则选择该主题包
                if not skip_legacy_pick and max_weight >= int(theme_list.preferred_thresholds):
                    max_index = weight_list.index(max_weight)
                    _commit_pack_pick(
                        all_theme_pack[max_index],
                        pack_name[max_index],
                        f"此次选择卡包关键词：{pack_name[max_index]}",
                    )
                    return

        except Exception as e:
            log.error(f"识别主题包出错:{e}")
            loop_count -= 1
            if loop_count < 0:
                log.error("无法选取主题包,尝试回到初始界面")
                back_init_menu()
                break
            continue

        refresh_pos = auto.find_element("mirror/theme_pack/refresh_assets.png") if refresh_times > 0 else None
        if refresh_pos and not _is_refresh_button_active(auto.screenshot, refresh_pos, scale):
            log.info("主题卡包刷新按钮已灰显，不再重复刷新")
            refresh_times = 0
        if refresh_times > 0 and auto.click_element("mirror/theme_pack/refresh_assets.png"):
            refresh_times -= 1
            auto.mouse_to_blank()
            auto.sleep(1.5)
            continue
        if refresh_times >= 0 and loop_count < 15:
            auto.mouse_to_blank(move_back=False)

        # 如果多次刷新仍无达到优选阈值的主题包，则选择权重最大的主题包
        if refresh_times <= 0:
            try:
                max_weight = max(weight_list)
                max_index = weight_list.index(max_weight)
                _commit_pack_pick(
                    all_theme_pack[max_index],
                    pack_name[max_index],
                    f"无匹配最低阈值的主题包，选择最高权重主题包\n此次选择卡包关键词：{pack_name[max_index]}",
                )
                return
            except Exception as e:
                log.error(f"选择主题包出错:{e},尝试回到初始界面")
                back_init_menu()
                break

        loop_count -= 1
        if loop_count < 20:
            auto.model = "normal"
        if loop_count < 10:
            auto.model = "aggressive"
        if loop_count < 0:
            log.error("无法选取主题包,尝试回到初始界面")
            back_init_menu()
            break
    log.error("无法选取主题包,尝试回到初始界面")
    back_init_menu()
