import re
import time
from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image

from module.automation import auto
from module.config import cfg
from module.logger import log
from utils.image_utils import ImageUtils


class _PrintedRoll(NamedTuple):
    threshold: str
    score: str
    clock: int
    marker: bool


class EventHandling:
    RABBIT_ENDINGS = ("这是只兔子。它那长长的耳朵证实了这点。", "这是只免子。它那长长的耳朵证实了这点。")
    BIRD_ENDING = (
        "在罪人默尔索整理栖木的时候，小鸟安静地在收容单元内游荡。"
        "看来它很喜欢罪人默尔索？小鸟将挂在栖木上的项链戴在了罪人身上")
    BONE_ENDING = (
        "在骨头碎片之间找到了仿佛在与我沟通的骨头。我无法确定这是否就是我所寻觅之物。"
        "或许我只是随意为那之间的某具白骨赋予了意义。")
    # 高概率的成功系
    SUCCESS_LEVEL_ASSETS = (
        "event/very_high.png",
        "event/high.png",
        "event/normal.png",
    )
    # 低概率的红色（失败）系
    WARN_LEVEL_ASSETS = (
        "event/low.png",
        "event/very_low.png",
    )
    SUCCESS_LEVEL_PRIORITY = ("very high", "high", "normal", "low", "very low")
    SUCCESS_LEVEL_THRESHOLD = 0.74
    ACTION_RETRY_INTERVAL = 0.75
    SINNER_COUNT = 12
    ROSE_QUESTION = ("让哪位罪人折断它的荆棘？", "色欲/嫉妒有利")
    SHADOW_QUESTION = ("哪位罪人能阻止那人影？", "傲慢/嫉妒有利")
    KNIGHT_QUESTION = ("哪位罪人能够获得骑士的加护？", "傲慢有利")
    KROMER_QUESTION = ("谁能抓住这个破绽？", "暴怒有利")
    KNIGHT_STORY = "骑士伸出手来，在她冰冷的触摸之下，难以忍受的悲伤如潮水般涌来。"
    NEEDLE_LINES = ("用翅膀拿着针线的鸡两眼闪闪地望向了罪人。", "总得有人来做。可没法对那祈求的眼神视而不见。")
    NEEDLE_QUESTION = ("最为心灵手巧的罪人是谁呢？", "色欲有利")
    HUNTER_QUESTION = ("应该让谁上前？", "傲慢有利")
    STONE_QUESTION = ("谁来放下石头？", "怠惰/忧郁有利")
    WRATH_QUESTION = ("应该让谁上前？", "暴怒/忧郁有利")
    GIFT_QUESTION = "让哪位罪人带上礼物？"
    PERMIT_QUESTION = "让哪位罪人去获取许可？"
    PERMIT_AFFINITIES = ("色欲/怠惰有利", "色欲/怠情有利")
    POLE_QUESTION = ("让哪位罪人去把电线杆拔出来？", "傲慢/嫉妒有利")
    PRIDE_QUESTION = ("应该让谁去呢？", "傲慢/嫉妒有利")
    GLARE_QUESTION = ("应该让谁完成？", "暴食/嫉妒有利")
    # Coarse strokes of the three REC letters. In a near-white scene the
    # moving background can mask the C in a normal contrast OCR pass.
    REC_LETTERS = tuple(tuple(int(v == "#") for v in row) for row in (
        ".........................",
        "..####.....####.....##...",
        "..#####...######...####..",
        "..#...#...##......##..##.",
        "..#...#...##......##.....",
        "..#####...#####...##.....",
        "..####....#####...##.....",
        "..#.##....##......##.....",
        "..#..##...##......##..##.",
        "..#..##...#####...#####..",
        "..#...#...#####....####..",
        ".........................",
    ))
    PAIRED_ICON_QUESTIONS = ("让哪位罪人追击？", "让谁来拥抱呢？", "应该让谁来安慰它？", "应该让谁阅读？", "让哪位罪人传话？")
    # The localized Sloth glyph reads as 怠情 on both independent strips.
    TRIPLE_QUESTION = ("应该让谁完成？", "怠情/色欲/傲慢有利")
    FAIRY_CHOICE = ("该如何抉择？", "暴食/忧郁有利")
    STEP_QUESTION = ("让哪位罪人上前？", "暴怒/色欲有利")
    SLOTH_ENVY_QUESTION = ("让哪位罪人上前？", "怠惰/嫉妒有利")
    INTERCOM_QUESTION = ("让哪位罪人上前？", "色欲/忧郁有利")
    HUNTER_LINES = ("套索精准地瞄准了我们。", "一瞬间，充满力量的套索向罪人们挥来。")
    TEACHING_QUESTION = ("Who will put his teaching into practice?", "暴食有利")
    PRAYER_QUESTION = ("应该让谁去呢？", "暴食/色欲有利")
    PRAYER_LINES = ("低头祈祷时听到了喇叭的乐声。我并没有抬头，而是继续欣赏着那声", "音，因为祈祷正应如此。")

    def __init__(self):
        self.last_action_time = float("-inf")
        self.fallback_offset = 0

    def _can_retry(self, now: float) -> bool:
        return now - self.last_action_time >= self.ACTION_RETRY_INTERVAL

    @staticmethod
    def pending_sinner_check(controller) -> bool:
        """Both the empty portrait and SKIP must be visible before selection."""
        return bool(controller.find_element("event/perform_the_check_feature_assets.png", threshold=0.90, model="clam")
                    and controller.find_element("event/skip_assets.png", threshold=0.81, model="clam"))

    @staticmethod
    def choices_visible(controller) -> bool:
        """The choices heading and SKIP alone can both match under a pause dialog."""
        image = getattr(controller, "screenshot", None)
        if not isinstance(image, Image.Image) or image.height < 720 or abs(image.width / image.height - 16 / 9) > .02:
            return False
        scale = image.height / 1440
        box = tuple(round(v * scale) for v in (1368, 178, 1704, 310))
        title = np.asarray(image.crop(box).convert("L"))
        return bool((title > 180).mean() >= .02
                    and controller.find_element("event/choices_assets.png", threshold=.81, model="clam")
                    and controller.find_element("event/select_first_option_assets.png", threshold=.81, model="clam")
                    and controller.find_element("event/skip_assets.png", threshold=.81, model="clam"))

    @staticmethod
    def event_timer_region(screenshot, *, result=False) -> np.ndarray | None:
        """Locate REC during a blank introduction or an explicitly identified result."""
        if screenshot is None:
            return None
        image = np.asarray(screenshot)
        if image.ndim not in (2, 3) or image.size == 0:
            return None
        h, w = image.shape[:2]
        if abs(w / h - 16 / 9) > 0.02:
            return None
        scale = h / 1440
        panel = image[round(530 * scale):round(1020 * scale), round(1440 * scale):round(2330 * scale)]
        if not panel.size or (not result and np.count_nonzero(panel > 36) > panel.size / 100):
            return None
        timer = image[round(242 * scale):round(322 * scale), round(153 * scale):round(424 * scale)]
        return timer if timer.size else None

    @classmethod
    def intro_clock(cls, screenshot, *, result=False) -> int | None:
        from module.ocr import ocr

        timer = cls.event_timer_region(screenshot, result=result)
        if timer is None:
            return None
        if timer.ndim == 2:
            timer = cv2.cvtColor(timer, cv2.COLOR_GRAY2RGB)
        try:
            tokens = getattr(ocr.run(timer), "txts", None)
        except (ValueError, RuntimeError, cv2.error):
            return None
        if tokens is None or not 1 <= len(tokens) <= 3:
            return None
        # REC sometimes splits at the first colon or reads the fixed zero
        # prefix as 0O. Never correct a digit in the changing part of the time.
        text = "".join(str(t).strip() for t in tokens).replace("：", ":")
        stamp = re.fullmatch(r"0[0Oo]:{0,2}00:?([0-5][0-9])[:.]([0-9]{2})", text)
        return int(stamp[1]) * 100 + int(stamp[2]) if stamp else None

    @classmethod
    def check_question(cls, screenshot):
        """Identify an idle question or completed narration before the selection panel opens."""
        from module.ocr import ocr

        if cls.event_timer_region(screenshot) is None:
            return None
        frame = np.asarray(screenshot)
        h = frame.shape[0]
        if h < 720:
            return None
        scale = h / 1440
        margin = frame[round(298 * scale):round(348 * scale), round(22 * scale):round(71 * scale)]
        if not margin.size or margin.max() >= 20:
            return None
        heading = frame[round(207 * scale):round(504 * scale), round(1450 * scale):round(2310 * scale)]
        if heading.ndim == 2:
            heading = cv2.cvtColor(heading, cv2.COLOR_GRAY2RGB)
        try:
            result = ocr.run(heading)
            words = getattr(result, "txts", None)
            scores = getattr(result, "scores", None)
            if words is None or len(words) == 0:
                return cls._finished_narration(screenshot, frame, scale)
            if scores is None or not 2 <= len(words) == len(scores) <= 5:
                return None
            question = str(words[-1]).strip().replace("?", "？")
            affinity = str(words[-2]).strip()
            if any(k in "".join(map(str, words)) for k in ("确认", "是否", "取消", "放弃", "购买", "退出")):
                return None
            if (question in (cls.ROSE_QUESTION[0], cls.SHADOW_QUESTION[0])
                    and scale == 1 and len(words) == 3):
                return cls._refracted_check(screenshot, frame, result, question)
            if question == cls.KROMER_QUESTION[0]:
                if (scale != 1 or (question, affinity) != cls.KROMER_QUESTION or len(words) != 2
                        or not all(.95 <= float(s) <= 1 for s in scores) or not cls._lit_question_card(frame, scale)
                        or not cls._kromer_intro(frame, result)):
                    return None
                clock = cls.intro_clock(screenshot)
                return (*cls.KROMER_QUESTION, clock) if clock is not None else None
            if question == cls.KNIGHT_QUESTION[0]:
                if ((question, affinity) != cls.KNIGHT_QUESTION or len(words) != 2
                        or not all(.95 <= float(s) <= 1 for s in scores) or not cls._lit_question_card(frame, scale)):
                    return None
                story = ocr.run(frame[round(645*scale):round(876*scale), round(129*scale):round(1313*scale)])
                if (not story.txts or len(story.txts) != 2 or "".join(story.txts) != cls.KNIGHT_STORY
                        or story.scores is None or len(story.scores) != 2
                        or not all(.95 <= float(s) <= 1 for s in story.scores)):
                    return None
                clock = cls.intro_clock(screenshot)
                return (*cls.KNIGHT_QUESTION, clock) if clock is not None else None
            if question == cls.PERMIT_QUESTION:
                return cls._permit_question(result, frame, affinity)
            if question == cls.POLE_QUESTION[0]:
                return cls._pole_question(result, frame, scale)
            if question == cls.STONE_QUESTION[0] and affinity in ("怠惰/忧郁有利", "怠情/忧郁有利"):
                return cls._bright_question(result, frame, scale, cls.STONE_QUESTION)
            if question == cls.PRIDE_QUESTION[0] and affinity in ("业姿傲慢/嫉妒有利", "业姿傲慢/嫉炉有利"):
                return cls._bright_question(result, frame, scale, cls.PRIDE_QUESTION)
            if question == cls.HUNTER_QUESTION[0] and affinity == cls.HUNTER_QUESTION[1]:
                if len(words) != 2 or not all(.95 <= float(s) <= 1 for s in scores):
                    return None
                # Branches obscure the clock digits. Match the full story, then
                # require independent motion beside REC and in the timer itself.
                def crop(x1, y1, x2, y2):
                    patch = frame[round(y1*scale):round(y2*scale), round(x1*scale):round(x2*scale)]
                    return cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY) if patch.ndim == 3 else patch

                story = ocr.run(crop(129, 645, 1313, 876))
                if (story.txts is None or tuple(story.txts) != cls.HUNTER_LINES or story.scores is None
                        or len(story.scores) != 2 or not all(.95 <= float(s) <= 1 for s in story.scores)):
                    return None
                return (*cls.HUNTER_QUESTION, (crop(273, 242, 400, 322).copy(), crop(1120, 255, 1180, 306).copy()))
            if question.replace(" ", "") == "Whowillputhisteachingintopractice？":
                # The green symbol can be read as 必. Read the text again
                # without the icon instead of accepting arbitrary prefixes.
                if (len(words) != 2 or affinity.replace(" ", "") not in ("暴食有利", "必暴食有利")
                        or not .95 <= float(scores[0]) <= 1 or not .92 <= float(scores[1]) <= 1):
                    return None
                motion = cls._teaching_motion(frame, scale, question=True)
                return (*cls.TEACHING_QUESTION, motion) if motion is not None else None
            if question.replace(" ", "") == "Whowillhelpthechild？":
                if (len(words) != 2 or affinity != "傲慢有利"
                        or not .95 <= float(scores[0]) <= 1 or not .90 <= float(scores[1]) <= 1
                        or not cls._single_affinity_heading(frame, scale, child=True)):
                    return None
                clock = cls.intro_clock(screenshot)
                return ("Who will help the child?", affinity, clock) if clock is not None else None
            if (question, affinity) == cls.FAIRY_CHOICE:
                return cls._fairy_choice(result, frame, scale)
            if question in ("谁将给出我们的答案？", "该如何抉择？", "该如何快择？", "该如何扶择？"):
                # Preserve the observed pair as the key for the next frame.
                # An OCR variant must never choose a sinner or a skill.
                choice = question.startswith("该如何")
                # On the Gloom/Sloth card the first icon became a separate Q.
                # Only remove that fragment after checking its position and both icons.
                split_icon = (scale == 1 and tuple(words) == ("Q", "忧郁/怠情有利", "该如何抉择？"))
                if split_icon:
                    if not cls._gloom_icons(result, frame):
                        return None
                    words, scores = words[1:], scores[1:]
                names = (("忧郁/怠惰有利", "忧郁/怠情有利", "嫉妒/暴食/怠惰有利", "嫉妒/暴食/怠情有利")
                         if choice else ("色欲/怠情有利", "色欲/怠惰有利"))
                if (len(words) != 2 or not (.85 if choice else .95) <= float(scores[-1]) <= 1
                        or not (.85 if choice else .90) <= float(scores[-2]) <= 1 or affinity not in names):
                    return None
                title_min = .95
                if choice:
                    if float(scores[-2]) < .90:
                        pair = ocr.run(frame[round(250*scale):round(350*scale), round(1760*scale):round(2140*scale)])
                        if (pair.txts is None or pair.scores is None or len(pair.txts) != 1 or len(pair.scores) != 1
                                or not .90 <= float(pair.scores[0]) <= 1
                                or pair.txts[0] not in ("忧郁/怠惰有利", "嫉妒/暴食/怠惰有利")):
                            return None
                    if question == "该如何抉择？" and not split_icon:
                        title_min = .90
                    # Isolate dark title ink from the bars behind 抉.
                    crop = frame[round(337*scale):round(446*scale), round(1550*scale):round(2200*scale)]
                    if crop.ndim == 3:
                        crop = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
                    crop = cv2.threshold(crop, 90, 255, cv2.THRESH_BINARY)[1]
                    question = "该如何抉择？"
                else:
                    crop = frame[round(325*scale):round(460*scale), round(1630*scale):round(2150*scale)]
                title = ocr.run(crop)
                if (title.txts is None or title.scores is None or len(title.txts) != 1 or len(title.scores) != 1
                        or not title_min <= float(title.scores[0]) <= 1 or str(title.txts[0]).replace("?", "？") != question):
                    return None
                clock = cls.intro_clock(screenshot)
                return (question, affinity, clock) if clock is not None else None
            if question == cls.NEEDLE_QUESTION[0]:
                if (len(words) not in (2, 3) or (len(words) == 3 and words[0] != "囍")
                        or not .95 <= float(scores[-1]) <= 1
                        or affinity.replace(" ", "") not in ("色欲有利", "慧色欲有利", "茗色欲有利")
                        or not cls._single_affinity_heading(frame, scale, needle=True)):
                    return None
                clock = cls.intro_clock(screenshot)
                return (*cls.NEEDLE_QUESTION, clock) if clock is not None else None
            if question == cls.STEP_QUESTION[0] and affinity in (cls.STEP_QUESTION[1], "茗" + cls.STEP_QUESTION[1]):
                # The shared title also occurs on Lust and Sloth/Envy cards.
                # Verify both printed lines away from the icons before using REC.
                if not cls._wrath_lust_heading(result, scale, question):
                    return None
                pair = cls._sinner_intro_pair(frame, scale, question, affinity)
                clock = cls.intro_clock(screenshot) if pair == cls.STEP_QUESTION[1] else None
                return (*cls.STEP_QUESTION, clock) if clock is not None else None
            if question in (cls.STEP_QUESTION[0], "让哪位罪人止前？") and affinity.startswith(("茗必", "基必")):
                # A fused icon or 止 is never enough. Read the printed title,
                # both affinities and REC again without those two icons.
                title, pair = cls.STEP_QUESTION[0], "色欲/暴食有利"
                if (not cls._lust_gluttony_heading(result, scale)
                        or cls._sinner_intro_pair(frame, scale, title, pair) != pair):
                    return None
                clock = cls.intro_clock(screenshot)
                return (title, pair, clock) if clock is not None else None
            if (question, affinity) == cls.INTERCOM_QUESTION:
                # At 1440p the wide read scored .924 on this title. Require
                # the original two lines plus independent REC, title and pair.
                boxes = np.asarray(getattr(result, "boxes", None), dtype=float)
                if (scale != 1 or len(words) != 2 or not .95 <= float(scores[0]) <= 1
                        or not .90 <= float(scores[1]) <= 1 or boxes.shape != (2, 4, 2)
                        or not np.isfinite(boxes).all()):
                    return None
                bounds = np.column_stack((boxes.min(axis=1), boxes.max(axis=1)))
                if (np.max(np.abs(bounds - [[351, 68, 645, 115], [279, 161, 566, 202]])) > 10
                        or cls._sinner_intro_pair(frame, scale, question, affinity) != affinity):
                    return None
                clock = cls.intro_clock(screenshot)
                return (*cls.INTERCOM_QUESTION, clock) if clock is not None else None
            if (question, affinity) == cls.SLOTH_ENVY_QUESTION:
                return cls._sloth_envy_question(result, frame, scale)
            if question == "让哪位罪人止前？" and affinity in ("怠情/暴食有利", "怠惰/暴食有利"):
                if len(words) != 2 or not .90 <= float(scores[-1]) <= 1 or not .90 <= float(scores[-2]) <= 1:
                    return None
                crop = frame[round(337 * scale):round(446 * scale), round(1550 * scale):round(2200 * scale)]
                if crop.ndim == 3:
                    crop = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
                crop = cv2.threshold(crop, 90, 255, cv2.THRESH_BINARY)[1]
                title = ocr.run(crop)
                if (title.txts is None or title.scores is None or len(title.txts) != 1 or len(title.scores) != 1
                        or not .95 <= float(title.scores[0]) <= 1
                        or str(title.txts[0]).replace("?", "？") != "让哪位罪人上前？"):
                    return None
                clock = cls.intro_clock(screenshot)
                return ("让哪位罪人上前？", affinity, clock) if clock is not None else None
            if question in ("让哪位罪人上前？", "让哪位罪人止前？"):
                if len(words) != 2 or not .90 <= float(scores[-1]) <= 1:
                    return None
                # The same question has separate single-affinity pages. Never
                # infer the name from the title, or strip part of a pair.
                if affinity == "嫉妒有利":
                    if not .95 <= float(scores[0]) <= 1 or not cls._lit_question_card(frame, scale):
                        return None
                    single = affinity
                elif re.fullmatch("[一-鿿]?色[欲饮]有利", affinity.replace(" ", "")):
                    single = "色欲有利"
                else:
                    return None
                if not cls._single_affinity_heading(frame, scale, single=single):
                    return None
                clock = cls.intro_clock(screenshot)
                return ("让哪位罪人上前？", single, clock) if clock is not None else None
            mansion = question == "应该让谁完成？"
            if not affinity.endswith("有利") or not .90 <= float(scores[-1]) <= 1:
                return None
            if mansion and affinity in (cls.GLARE_QUESTION[1], "必姿" + cls.GLARE_QUESTION[1]):
                return cls._glare_question(result, frame, scale)
            if (question, affinity) in (
                ("应该让谁完成？", "色欲/忧郁有利"), cls.WRATH_QUESTION,
                ("应该让谁完成？", "暴食/忧郁有利"), cls.TRIPLE_QUESTION,
            ):
                # Same question as other events, different printed affinities.
                # Check the two separate lines before reading each one again.
                boxes = np.asarray(getattr(result, "boxes", None), dtype=float)
                if (len(words) != 2 or boxes.shape != (2, 4, 2) or not np.isfinite(boxes).all()
                        or not .95 <= float(scores[1]) <= 1):
                    return None
                triple = (question, affinity) == cls.TRIPLE_QUESTION
                if not (.90 if triple else .95) <= float(scores[0]) <= 1:
                    # On the 720p and 1080p captures the correct line scores
                    # .92-.94. Require the complete two-line card again at .95.
                    if ((question, affinity) != cls.WRATH_QUESTION or not .90 <= float(scores[0]) < .95
                            or scale not in (.5, .75)):
                        return None
                    card = ocr.run(cv2.resize(heading, (960, 332), interpolation=cv2.INTER_CUBIC))
                    if (card.txts is None or tuple(card.txts) != (affinity, question)
                            or card.scores is None or len(card.scores) != 2
                            or not all(.95 <= float(v) <= 1 for v in card.scores)):
                        return None
                bounds = np.column_stack((boxes.min(axis=1), boxes.max(axis=1))) / scale
                line = [324, 69, 731, 114] if triple else [351, 68, 645, 115]
                if (np.max(np.abs(bounds - [line, [298, 161, 546, 202]])) > 12
                        or cls._sinner_intro_pair(frame, scale, question, affinity) != affinity):
                    return None
                clock = cls.intro_clock(screenshot)
                return (question, affinity, clock) if clock is not None else None
            if question == "谁将被派上前去？":
                # The two icons merge into the affinity line. Accept only
                # the observed joined layouts, then re-read the printed
                # names alone. The full heading is never used to pick anyone.
                pair = "暴食/色欲有利"
                if len(words) != 2 or not .95 <= float(scores[-1]) <= 1:
                    return None
                if affinity == pair:
                    if not .95 <= float(scores[0]) <= 1:
                        return None
                else:
                    if (affinity not in {"慧暴食/色欲有利", "必餐暴食/色欲有利", "必茗暴食/色饮有利"}
                            or not .79 <= float(scores[0]) <= 1):
                        return None
                    boxes = np.asarray(getattr(result, "boxes", None), dtype=float)
                    if boxes.shape != (2, 4, 2) or not np.isfinite(boxes).all():
                        return None
                    x, y = (boxes[0] / scale).T
                    if not (210 <= x.min() <= 240 and 635 <= x.max() <= 665
                            and 48 <= y.min() <= 78 and 106 <= y.max() <= 130):
                        return None
                if cls._sinner_intro_pair(frame, scale, question, pair) != pair:
                    return None
                clock = cls.intro_clock(screenshot)
                return (question, pair, clock) if clock is not None else None
            if not mansion and question not in {"应该让谁去呢？", "让谁去交谈？", "让哪位罪人靠近？", "让哪位罪人带上礼物？"}:
                if question in ("让哪位罪人尝试？", cls.WRATH_QUESTION[0]) and affinity == "茗暴怒/色欲有利":
                    # The icon merges with the line on two different cards. Check
                    # the title width before the independent REC, title and pair reads.
                    if not cls._wrath_lust_heading(result, scale, question):
                        return None
                elif question in cls.PAIRED_ICON_QUESTIONS and (len(words) != 2 or affinity.startswith("必业")):
                    if not cls._paired_affinity_icons(result, scale, question):
                        return None
                elif len(words) != 2 or not all(.95 <= float(score) <= 1 for score in scores):
                    return None
                if question == "要拜托哪位罪人呢？":
                    # This title is outside the usual 让谁 prefix. Require its full
                    # two-line layout as well as the independent title, pair and REC.
                    boxes = np.asarray(getattr(result, "boxes", None), dtype=float)
                    if (scale != 1 or affinity != "色欲/忧郁有利" or boxes.shape != (2, 4, 2)
                            or not np.isfinite(boxes).all()):
                        return None
                    bounds = np.column_stack((boxes.min(axis=1), boxes.max(axis=1)))
                    if np.max(np.abs(bounds - [[352, 68, 645, 114], [260, 163, 585, 201]])) > 10:
                        return None
                elif (not re.fullmatch(r"(?:应该让谁|让谁|让哪位罪人)[一-鿿]{2,10}？", question)
                        or any(k in question for k in ("消耗", "花费", "放弃", "扣除", "终止", "狂气", "支付", "领取"))):
                    return None
                pair = cls._sinner_intro_pair(frame, scale, question, affinity)
                clock = cls.intro_clock(screenshot) if pair else None
                if (clock is None and frame.shape[:2] == (1440, 2560)
                        and (question, pair) == ("让谁来拥抱呢？", "暴食/傲慢有利")
                        and len(words) == 3 and words[0] == "必业"):
                    clock = cls._hug_clock(frame)
                return (question, pair, clock) if clock is not None else None
            # On the gear event the two icons merge with 嫉妒. Even a
            # confident 720p heading can say 嫉炉, so verify the printed pair.
            envy = question == "应该让谁去呢？" and affinity.replace(" ", "") in {
                "必嫉妒/暴食有利", "每必嫉妒/暴食有利", "必嫉炉/暴食有利",
            }
            if envy or mansion or not .90 <= float(scores[-2]) <= 1:
                # The icon before the pair can join the first word. Read
                # only the printed names, never infer them from the icon.
                if not .80 <= float(scores[-2]) <= 1 or "/" not in affinity:
                    return None
                if envy:
                    if len(words) != 2 or float(scores[-1]) < .95:
                        return None
                    strip = frame[round(232 * scale):round(350 * scale), round(1778 * scale):round(2105 * scale)]
                    if scale != 1:
                        strip = np.asarray(Image.fromarray(strip).resize((327, 118)))
                else:
                    strip = frame[round(245 * scale):round(349 * scale), round(1785 * scale):round(2120 * scale)]
                if strip.ndim == 2:
                    strip = cv2.cvtColor(strip, cv2.COLOR_GRAY2RGB)
                pair = ocr.run(strip)
                if (pair.txts is None or pair.scores is None or len(pair.txts) != 1 or len(pair.scores) != 1
                        or not .90 <= float(pair.scores[0]) <= 1):
                    return None
                clean = str(pair.txts[0]).replace(" ", "")
                if envy and clean != "嫉妒/暴食有利":
                    return None
                if mansion and (clean != "色欲/暴食有利" or not affinity.replace(" ", "").endswith(clean)):
                    return None
                sin = r"(?:暴怒|色欲|怠惰|暴食|忧郁|傲慢|嫉妒)"
                if (not re.fullmatch(f"{sin}/{sin}有利", clean)
                        or clean.partition("/")[2] != affinity.replace(" ", "").partition("/")[2]):
                    return None
                affinity = clean
        except (AttributeError, TypeError, ValueError, RuntimeError, cv2.error):
            return None
        clock = cls.intro_clock(screenshot)
        if (clock is None and (question, affinity) == cls.PRAYER_QUESTION and len(words) == 2
                and .95 <= float(scores[-1]) <= 1):
            clock = cls._prayer_motion(frame, scale, question=True)
        if clock is None and question == cls.GIFT_QUESTION:
            # Snow behind the fixed zero prefix can obscure it. Only on this
            # known prompt, require REC and a complete SS.hh in separate crops.
            clock = cls._gift_clock(frame, scale, heading=result if affinity == "怠情/暴食有利" else None)
        if (clock is None and question == "让谁去交谈？" and affinity == "忧郁/傲慢有利"
                and float(scores[-1]) >= .95):
            # Bright scenery can erase the changing digits completely. Keep
            # two independent visual observations, never invent a clock value.
            clock = cls._obscured_recording(frame, scale)
        if clock is None:
            return None
        return question, affinity, clock

    @classmethod
    def _permit_question(cls, reading: object, frame: np.ndarray, affinity: str) -> tuple | None:
        """The F8 permission check obscures the changing digits. Verify the visible 00 and REC."""
        from module.ocr import ocr

        if (frame.shape[:2] != (1440, 2560) or frame.dtype != np.uint8 or len(reading.txts) != 2
                or affinity not in cls.PERMIT_AFFINITIES or not .90 <= float(reading.scores[0]) <= 1
                or not .95 <= float(reading.scores[1]) <= 1 or not cls._lit_question_card(frame, 1.)):
            return None
        boxes = np.asarray(getattr(reading, "boxes", None), dtype=float)
        if boxes.shape != (2, 4, 2) or not np.isfinite(boxes).all():
            return None
        bounds = np.column_stack((boxes.min(axis=1), boxes.max(axis=1)))
        if np.max(np.abs(bounds - [[353, 68, 645, 113], [222, 162, 623, 201]])) > 12:
            return None
        pixels = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) if frame.ndim == 3 else frame
        if (pixels[242:322, 273:400] > 215).mean() < .60:
            return None
        prefix, rec = pixels[242:320, 146:232], pixels[244:319, 1160:1270]
        if min(prefix.std(), rec.std()) < 20:
            return None
        for crop, word, minimum in ((pixels[325:460, 1630:2150], cls.PERMIT_QUESTION, .95),
                                    (pixels[245:349, 1785:2120], affinity, .93),
                                    (prefix, "00", .96), (rec, "REC", .98)):
            label = ocr.run(crop)
            if (not label.txts or not label.scores or len(label.txts) != 1 or len(label.scores) != 1
                    or label.txts[0].replace("?", "？") != word or not minimum <= float(label.scores[0]) <= 1):
                return None
        return cls.PERMIT_QUESTION, affinity, (prefix.copy(), rec.copy())

    @classmethod
    def _permit_moved(cls, before: object, after: object) -> bool:
        """Reject a static scene translated by camera shake or brightened by a flash."""
        if not isinstance(before, tuple) or not isinstance(after, tuple) or len(before) != 2 or len(after) != 2:
            return False
        for a, b, shape in zip(before, after, ((78, 86), (75, 110)), strict=True):
            if not all(isinstance(p, np.ndarray) and p.shape == shape and p.dtype == np.uint8 for p in (a, b)):
                return False
            template = a[8:-8, 8:-8]
            _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(b, template, cv2.TM_CCOEFF_NORMED))
            # Saved frames match at .928/.987. Residual variation after alignment
            # is 12.93/4.03. Uniform brightness shifts have no residual variation.
            if not score >= .90:
                return False
            moved = b[y:y+template.shape[0], x:x+template.shape[1]]
            if not 2.0 <= (template.astype(np.float32) - moved).std() <= 20.0:
                return False
        return cls._recording_changed(before, after)

    @classmethod
    def _pole_question(cls, reading: object, frame: np.ndarray, scale: float) -> tuple | None:
        """The moon hides the running digits. Require the printed clock prefix and REC instead."""
        from module.ocr import ocr

        title, affinity = cls.POLE_QUESTION
        # The pride icon can be a separate glyph at 1080p. The icon and
        # its merged variants are never evidence for the actual affinity.
        prefixes = {
            ("姿傲慢/嫉妒有利",): [[273, 64, 647, 117]],
            ("业", "姿傲慢/嫉妒有利"): [[233, 72, 292, 107], [269, 65, 647, 117]],
            ("业傲慢/嫉炉有利",): [[226, 62, 648, 118]],
            (affinity,): [[351, 68, 645, 115]],
        }
        lines = prefixes.get(tuple(reading.txts[:-1]))
        boxes = np.asarray(getattr(reading, "boxes", None), dtype=float)
        if (not lines or boxes.shape != (len(lines)+1, 4, 2) or not np.isfinite(boxes).all()
                or not .85 <= float(reading.scores[-2]) <= 1 or not .95 <= float(reading.scores[-1]) <= 1
                or not cls._lit_question_card(frame, scale)):
            return None
        bounds = np.column_stack((boxes.min(axis=1), boxes.max(axis=1))) / scale
        if np.max(np.abs(bounds - [*lines, [165, 163, 681, 201]])) > 12:
            return None

        def crop(x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
            area = frame[round(y1*scale):round(y2*scale), round(x1*scale):round(x2*scale)]
            if area.ndim == 3:
                area = cv2.cvtColor(area, cv2.COLOR_RGB2GRAY)
            return cv2.resize(area, (x2-x1, y2-y1))

        def matches(area: np.ndarray, expected: str, confidence: float) -> bool:
            line = ocr.run(area)
            return (line.txts is not None and len(line.txts) == 1 and line.scores is not None
                    and len(line.scores) == 1 and confidence <= float(line.scores[0]) <= 1
                    and str(line.txts[0]).strip().replace("?", "？") == expected)

        clock, rec = crop(152, 242, 265, 310), crop(1160, 244, 1270, 319)
        if (min(clock.std(), rec.std()) < 20 or (crop(273, 242, 400, 322) > 215).mean() < .50
                or not matches(crop(1560, 330, 2190, 455), title, .95)
                or not matches(crop(1785, 245, 2120, 349), affinity, .85 if scale == .5 else .90)
                or (scale == .5 and not matches(crop(1788, 248, 2110, 344), affinity, .89))
                or not matches(clock, "00:00", .90) or not matches(rec, "REC", .95)):
            return None
        return title, affinity, (clock, rec)

    @classmethod
    def _gloom_icons(cls, reading: object, frame: np.ndarray) -> bool:
        """Verify the extra icon on the 1440p question with an independent affinity read."""
        from module.ocr import ocr

        boxes = np.asarray(getattr(reading, "boxes", None), dtype=float)
        if (boxes.shape != (3, 4, 2) or not np.isfinite(boxes).all()
                or not 0 < float(reading.scores[0]) <= .75 or not .90 <= float(reading.scores[1]) <= 1
                or not cls._lit_question_card(frame, 1) or frame[1230:1345, 2090:2430].max() > 60):
            return False
        bounds = np.column_stack((boxes.min(axis=1), boxes.max(axis=1)))
        if np.max(np.abs(bounds - [[229, 71, 293, 111], [350, 70, 645, 116], [317, 161, 530, 204]])) > 9:
            return False
        icons = frame[246:346, 1655:1799]
        if icons.ndim == 3:
            icons = cv2.cvtColor(icons, cv2.COLOR_RGB2GRAY)
        parts = cv2.connectedComponentsWithStats((icons < 50).astype(np.uint8))[2][1:]
        rings = sorted(tuple(row[:4]) for row in parts if row[4] > 100)
        if len(rings) != 2 or np.max(np.abs(np.asarray(rings) - [[17, 27, 52, 52], [78, 27, 50, 52]])) > 4:
            return False
        pair = ocr.run(frame[248:356, 1788:2110])
        return (tuple(pair.txts or ()) == (reading.txts[1],) and len(pair.scores or ()) == 1
                and .90 <= float(pair.scores[0]) <= 1)

    @classmethod
    def _fairy_choice(cls, reading, frame, scale):
        """The forest crosses the timer and REC. Verify the choice card before sampling motion."""
        from module.ocr import ocr

        boxes = np.asarray(getattr(reading, "boxes", None), dtype=float)
        if (len(reading.txts) != 2 or boxes.shape != (2, 4, 2) or not np.isfinite(boxes).all()
                or not .95 <= float(reading.scores[0]) <= 1 or not .85 <= float(reading.scores[1]) <= 1
                or not cls._lit_question_card(frame, scale)):
            return None
        bounds = np.column_stack((boxes.min(axis=1), boxes.max(axis=1))) / scale
        if np.max(np.abs(bounds - [[350, 69, 645, 114], [318, 162, 529, 201]])) > 12:
            return None

        def crop(x1, y1, x2, y2):
            area = frame[round(y1*scale):round(y2*scale), round(x1*scale):round(x2*scale)]
            return cv2.cvtColor(area, cv2.COLOR_RGB2GRAY) if area.ndim == 3 else area

        # Isolate 抉 from the bars behind the title. Keep the original
        # resolution for the second line so the icons stay outside the crop.
        size = (975, 164) if scale == .5 else (650, 109)
        title = cv2.resize(crop(1550, 337, 2200, 446), size, interpolation=cv2.INTER_CUBIC)
        ink = cv2.threshold(title, 90, 255, cv2.THRESH_BINARY)[1]
        for image, expected in zip((ink, crop(1788, 248, 2110, 344)), cls.FAIRY_CHOICE):
            text = ocr.run(image)
            if (text.txts is None or text.scores is None or len(text.txts) != 1 or len(text.scores) != 1
                    or str(text.txts[0]).replace("?", "？") != expected or not .95 <= float(text.scores[0]) <= 1):
                return None
        timer, lamp = crop(273, 242, 400, 322), crop(1155, 248, 1178, 290)
        if min(timer.std(), lamp.std()) < 20:
            return None
        return (*cls.FAIRY_CHOICE, (timer.copy(), lamp.copy()))

    @classmethod
    def _bright_question(cls, reading, frame, scale, identity):
        """Two bright scenes obscure the REC digits. Never infer a timer
        from a partial number. Check both headings and sample separate regions.
        """
        from module.ocr import ocr

        title, affinity = identity
        stone = identity == cls.STONE_QUESTION
        boxes = np.asarray(getattr(reading, "boxes", None), dtype=float)
        if (len(reading.txts) != 2 or boxes.shape != (2, 4, 2) or not np.isfinite(boxes).all()
                or not (.80 if not stone and scale == .5 else .85) <= float(reading.scores[0]) <= 1 or not .95 <= float(reading.scores[1]) <= 1
                or not cls._lit_question_card(frame, scale)):
            return None
        first = [349, 68, 645, 115] if stone else [224, 63, 649, 118]
        bounds = np.column_stack((boxes.min(axis=1), boxes.max(axis=1))) / scale
        if np.max(np.abs(bounds - [first, [296, 160, 547, 205]])) > 12:
            return None

        def crop(x1, y1, x2, y2):
            part = frame[round(y1*scale):round(y2*scale), round(x1*scale):round(x2*scale)]
            if part.ndim == 3:
                part = cv2.cvtColor(part, cv2.COLOR_RGB2GRAY)
            return cv2.resize(part, (x2-x1, y2-y1)) if scale != 1 else part

        for rect, expected, confidence in (
            ((1630, 325, 2150, 460), (title,), .95),
            ((1785, 245, 2120, 349), (affinity, "怠情/忧郁有利") if stone else (affinity,),
             .9 if scale == 1 else .85),
        ):
            line = ocr.run(crop(*rect))
            if (line.txts is None or line.scores is None or len(line.txts) != 1 or len(line.scores) != 1
                    or str(line.txts[0]).strip().replace("?", "？") not in expected
                    or not confidence <= float(line.scores[0]) <= 1):
                return None
        if scale < 1 and (float(line.scores[0]) < .9 or float(reading.scores[0]) < .84):
            # Narrower crops exclude the two icons. A lower confidence
            # first reading alone must never authorize a transition.
            narrow = ocr.run(crop(1788, 248, 2110, 344))
            if (narrow.txts is None or narrow.scores is None or len(narrow.txts) != 1
                    or tuple(narrow.txts) != tuple(line.txts) or len(narrow.scores) != 1
                    or not .89 <= float(narrow.scores[0]) <= 1):
                return None
        timer, lamp = crop(273, 242, 400, 322), crop(1120, 255, 1180, 306)
        if min(timer.std(), lamp.std()) < 20:
            return None
        return (*identity, (timer.copy(), lamp.copy()))

    @classmethod
    def _kromer_intro(cls, frame, heading) -> bool:
        """Match the complete mid-fight narration before the portrait panel opens."""
        from module.ocr import ocr

        boxes = np.asarray(getattr(heading, "boxes", None), dtype=float)
        if boxes.shape != (2, 4, 2) or not np.isfinite(boxes).all():
            return False
        bounds = np.column_stack((boxes.min(axis=1), boxes.max(axis=1)))
        if np.max(np.abs(bounds - [[378, 68, 560, 116], [259, 162, 585, 201]])) > 10:
            return False
        title, affinity = cls.KROMER_QUESTION
        for patch, word in ((frame[235:324, 1176:1264], "REC"), (frame[242:342, 1800:2050], affinity),
                            (frame[330:453, 1600:2150], title)):
            line = ocr.run(patch)
            if (tuple(line.txts or ()) != (word,) or len(line.scores or ()) != 1
                    or not .95 <= float(line.scores[0]) <= 1):
                return False
        story = ocr.run(frame[645:954, 129:1313])
        lines = tuple(story.txts or ())
        return (len(lines) == len(story.scores or ()) == 3 and all(.95 <= float(s) <= 1 for s in story.scores)
                and lines[0].removesuffix("。") == "克罗默深深地喘着气。或许正是她成为那副姿态的代价"
                and lines[1] == "她的姿势凌乱，眼神则不知凝视着何方。"
                and lines[2] == "克罗默已经精神涣散，如今正是给她致命一击的时机。")

    @staticmethod
    def _needle_result(result) -> bool:
        """The two short chirps have low OCR confidence. Require all five narration lines."""
        lines, scores = result.txts, result.scores
        if (lines is None or scores is None or len(lines) != 7 or len(scores) != 7
                or any(not (.7 if i in (1, 5) else .92 if i == 6 else .95) <= float(v) <= 1
                       for i, v in enumerate(scores))):
            return False
        actor = re.fullmatch(r"缝合刚一结束，那只鸡就扑进了罪人[【\[]([一-龥]{2,6})[】\]]的怀里，像是想表达感", lines[3])
        return bool(actor and lines[0] == "动作虽然略显笨拙，但还是用规范的手法缝了起来。"
                    and lines[1].strip('“”"') == "叽。" and lines[2] == "幸好，鸡似乎感觉不到缝针的痛楚。"
                    and lines[4] == "激。" and lines[5].strip('“”"') == "叽叽！"
                    and lines[6].replace("【", "[").replace("】", "]") == f"罪人[{actor[1]}]十分困惑。")

    @classmethod
    def needle_award_advanced(cls, first: Image.Image, second: Image.Image, story_clock: int) -> bool:
        """Check the final receipt after the chicken story, never the gift selection dialog."""
        from module.ocr import ocr

        if (first is second or type(story_clock) is not int or story_clock < 0
                or any(not isinstance(im, Image.Image) or im.size != (2560, 1440) for im in (first, second))):
            return False
        try:
            rolls = [cls.completed_roll(im) for im in (first, second)]
            if (any(not r or r[:2] != ("14", "16") or type(r[2]) is not int for r in rolls)
                    or not story_clock < rolls[0][2] or not 0 < rolls[1][2] - rolls[0][2] <= 100
                    or not (rolls[0][3] is True or rolls[1][3] is True)):
                return False

            def single(reading: object, word: str) -> bool:
                return (tuple(reading.txts or ()) == (word,) and len(reading.scores or ()) == 1
                        and .95 <= float(reading.scores[0]) <= 1)

            for im in (first, second):
                frame = np.asarray(im.convert("L"))
                if (not cls._lit_question_card(frame, 1) or frame[1230:1345,2090:2430].max() > 60
                        or frame[298:348,22:71].max() >= 20):
                    return False
                line = ocr.run(frame[646:1016,129:1313])
                if not single(line, "获得E.G.O饰品脏污的针与线！"):
                    return False
                box = np.asarray(line.boxes, dtype=float)
                if (box.shape != (1,4,2) or not np.isfinite(box).all()
                        or np.max(np.abs(box[0].mean(axis=0) - [254,50])) > 10):
                    return False
                # The arrow lowered the full-text threshold score to .837.
                digits = cv2.threshold(frame[785:913,1500:1647], 61, 255, cv2.THRESH_BINARY)[1]
                if not single(ocr.run(digits), "14") or not single(ocr.run(frame[783:912,2030:2206]), "16"):
                    return False
            return True
        except (AttributeError, TypeError, ValueError, RuntimeError, cv2.error):
            return False

    @staticmethod
    def _intercom_ending(pixels: np.ndarray, story: object) -> bool:
        """Match the three printed lines, sinner, and roll in the 1440p intercom ending."""
        from module.ocr import ocr

        words, scores = story.txts, story.scores
        boxes = np.asarray(getattr(story, "boxes", None), dtype=float)
        # Scanlines turn the closing quotation mark into an opening one.
        # The name is also independently printed above the roll.
        if (words is None or len(words) != 3 or scores is None or len(scores) != 3
                or not .93 <= float(scores[0]) <= 1 or not all(.98 <= float(s) <= 1 for s in scores[1:])
                or not re.fullmatch("罪人希斯克利夫以“优[“”]的结果完成了工作。", words[0])
                or tuple(words[1:]) != ("离开收容单元的罪人胸前，多了一台会发出与收容单元内部类似的杂", "音的对讲机。")
                or boxes.shape != (3, 4, 2) or not np.isfinite(boxes).all()):
            return False
        bounds = np.column_stack((boxes.min(axis=1), boxes.max(axis=1)))
        if np.max(np.abs(bounds - [[24, 30, 652, 72], [25, 79, 1049, 115], [26, 126, 208, 162]])) > 10:
            return False
        # The up arrow touched 14 in the full panel (.832). Require both
        # numbers separately without the arrow, on every frame.
        threshold = cv2.threshold(pixels[785:913, 1500:1647], 61, 255, cv2.THRESH_BINARY)[1]
        for patch, expected in (
            (pixels[325:488, 1510:2210], ("高级定制", "红派裁缝之王希斯克利夫")),
            (threshold, ("14",)), (pixels[783:912, 2030:2206], ("15",)),
        ):
            row = ocr.run(patch)
            if (tuple(row.txts or ()) != expected or len(row.scores or ()) != len(expected)
                    or not all(.98 <= float(s) <= 1 for s in row.scores)):
                return False
        return True

    @classmethod
    def roll_ending_unchanged(cls, before: Image.Image, first: Image.Image, second: Image.Image,
                              first_clock: int, second_clock: int, *, threshold: str,
                              prior_roll: tuple | None = None) -> bool:
        """A complete ending was already printed before the roll input. Never authorize another click."""
        from module.ocr import ocr

        frames = (before, first, second)
        if (len({id(f) for f in frames}) != 3
                or any(not isinstance(f, Image.Image) or f.size != (2560, 1440) for f in frames)
                or not 0 < second_clock - first_clock <= 300):
            return False
        # In three recorded stalls the marker turned dark but the same success
        # (11 vs 13/16) and the entire ending remained for 2.29–13.32 REC seconds.
        try:
            start = cls.completed_roll(before)
            if (not start or start[0] != threshold or start[:2] not in (("11", "13"), ("11", "16"), ("14", "15"))
                    or type(start[2]) is not int or not 200 <= first_clock - start[2] <= 1500):
                return False
            # F3 bones: the whole 11 < 16 narration was visible on both accepted frames.
            # A _PrintedRoll already verifies the exact story, both glyphs, the dark skip
            # button and the full REC clock. A plain tuple can compare equal but lacks that proof.
            if isinstance(start, _PrintedRoll):
                if (start[:2] != ("11", "16") or not isinstance(prior_roll, _PrintedRoll)
                        or prior_roll.marker is not False or start.marker is not False
                        or type(prior_roll.clock) is not int or not cls.roll_advanced(prior_roll, start)):
                    return False
                for shot, stamp in ((first, first_clock), (second, second_clock)):
                    page = cls.completed_roll(shot)
                    if (not isinstance(page, _PrintedRoll) or page.marker is not False or page[:2] != start[:2]
                            or type(stamp) is not int or type(page.clock) is not int or page.clock != stamp):
                        return False
                return 0 < second_clock - first_clock <= 100
            if threshold == "14" and start[3] is not True:
                return False
            # The accepted pair can flash on its first frame only. Keep the
            # later frame as the text reference and never advance the same page.
            if start[3] is not True and not (
                start[3] is False and type(prior_roll) is tuple and len(prior_roll) == 4
                and prior_roll[3] is True and type(prior_roll[2]) is int and cls.roll_advanced(prior_roll, start)
            ):
                return False
            for shot, stamp in ((first, first_clock), (second, second_clock)):
                if cls.completed_roll(shot) != (*start[:2], stamp, False):
                    return False
            for shot in frames:
                pixels = np.asarray(shot.convert("L"))
                if not cls._lit_question_card(pixels, 1) or pixels[1230:1345, 2090:2430].max() > 60:
                    return False
                story = ocr.run(pixels[645:876, 129:1313])
                if threshold == "14":
                    if not cls._intercom_ending(pixels, story):
                        return False
                    continue
                if (not story.txts or not story.scores or len(story.txts) != 1 or len(story.scores) != 1
                        or story.txts[0] not in cls.RABBIT_ENDINGS or not .90 <= float(story.scores[0]) <= 1):
                    return False
                if float(story.scores[0]) < .95:
                    # Scanlines can weaken the wide read. Only a complete line
                    # in its original position can be verified on a second crop.
                    box = np.asarray(getattr(story, "boxes", None), dtype=float)
                    if box.shape != (1, 4, 2) or not np.isfinite(box).all():
                        return False
                    bounds = np.r_[box[0].min(axis=0), box[0].max(axis=0)]
                    if np.max(np.abs(bounds - [20, 23, 657, 80])) > 10:
                        return False
                    line = ocr.run(pixels[650:735, 120:870])
                    if (tuple(line.txts or ()) != (story.txts[0],) or len(line.scores or ()) != 1
                            or not .95 <= float(line.scores[0]) <= 1):
                        return False
            return True
        except (AttributeError, TypeError, ValueError, RuntimeError, cv2.error):
            return False

    @staticmethod
    def new_roll_story(before, image, threshold: str) -> bool:
        """Check newly printed text, not the brightness of the old illustration."""
        from module.ocr import ocr

        if (threshold not in ("11", "14", "16", "22") or not isinstance(image, Image.Image)
                or not isinstance(before, Image.Image) or before.size != image.size
                or image.height < 720 or abs(image.width / image.height - 16/9) > .02):
            return False
        scale = image.height / 1440

        def crop(frame, *box):
            return np.asarray(frame.crop(tuple(round(v*scale) for v in box)).convert("L"))

        for frame in (before, image):
            if (crop(frame, 22, 298, 71, 348).max() >= 20 or crop(frame, 2090, 1230, 2430, 1345).max() > 140
                    or not EventHandling._lit_question_card(np.asarray(frame), scale)):
                return False
        # A bright background outside the text used to veto the entire page.
        # Require new strokes across the line, including the second row for bones.
        strips = [(150, 673, 425, 713), (508, 673, 748, 713)]
        if threshold == "14":
            strips = [(166, 762, 592, 799), (162, 806, 977, 846)]
        elif threshold == "22":
            strips.append((180, 720, 1090, 760))
        elif threshold == "16":
            # Knight: the previous story also filled row one. Look at the
            # new second line beyond 来。 and the previously empty third line.
            strips = [(310, 720, 480, 760), (508, 720, 752, 760), (180, 765, 970, 803)]
        for strip in strips:
            ink = crop(image, *strip) > 158
            if ink.mean() < .08 or (crop(before, *strip)[ink] < 120).mean() < .65:
                return False

        if threshold == "14":
            return EventHandling._needle_result(ocr.run(crop(image, 129, 645, 1313, 1035)))
        # At 1080p the first two fragments can overlap by one character.
        if threshold == "22" and image.height == 1080:
            story = np.asarray(image.convert("L").resize((2560, 1440)).crop((129, 645, 1313, 876)))
        else:
            story = crop(image, 129, 645, 1313, 876)
        lines = ocr.run(story)
        if (lines.txts is None or lines.scores is None or len(lines.txts) != len(lines.scores)
                or not all(.95 <= float(score) <= 1 for score in lines.scores)):
            return False
        if threshold == "11":
            return len(lines.txts) == 1 and lines.txts[0] in EventHandling.RABBIT_ENDINGS
        if threshold == "16":
            return (len(lines.txts) == 3 and lines.txts[0] == "渐渐涌上心头的悲伤席卷了罪人良秀。"
                    and lines.txts[1] in ("骑士的手所触之处，都萦绕着彻骨的寒意。", "骑士的手所触之处，都蒙绕着彻骨的寒意。")
                    and lines.txts[2] == "这余留下来的究竟是自尊还是绝望，尚且无从得知。")
        return len(lines.txts) in (2, 3) and "".join(lines.txts) == EventHandling.BONE_ENDING

    @classmethod
    def _sloth_envy_question(cls, result, frame, scale):
        """This heading shares the Lust question, but the two icons shift the text to the right."""
        from module.ocr import ocr

        boxes = np.asarray(getattr(result, "boxes", None), dtype=float)
        if (boxes.shape != (2, 4, 2) or not np.isfinite(boxes).all()
                or not all(.90 <= float(s) <= 1 for s in result.scores)):
            return None
        bounds = np.column_stack((boxes.min(axis=1), boxes.max(axis=1))) / scale
        if np.max(np.abs(bounds - [[349, 68, 646, 115], [278, 160, 566, 202]])) > 12:
            return None

        def crop(x1, y1, x2, y2):
            patch = frame[round(y1*scale):round(y2*scale), round(x1*scale):round(x2*scale)]
            return cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY) if patch.ndim == 3 else patch

        def word(area, confidence):
            reading = ocr.run(crop(*area))
            if (reading.txts is None or reading.scores is None or len(reading.txts) != 1
                    or len(reading.scores) != 1 or not confidence <= float(reading.scores[0]) <= 1):
                return ""
            return str(reading.txts[0]).strip().replace("?", "？").replace("：", ":")

        if (word((1630, 325, 2150, 460), .95) != cls.SLOTH_ENVY_QUESTION[0]
                or word((1169, 242, 1268, 320), .95) != "REC"):
            return None
        timer = word((153, 242, 424, 322), .90)
        if re.fullmatch(r"00:00:[0-5][0-9]:[0-9]", timer):
            # The speech bubble hides a digit. Never infer that digit: two
            # independent moving regions must pass the existing REC check.
            return (*cls.SLOTH_ENVY_QUESTION,
                    (crop(273, 242, 400, 322).copy(), crop(1120, 255, 1180, 306).copy()))
        stamp = re.fullmatch(r"00:00:([0-5][0-9]):?([0-9]{2})", timer)
        if stamp and word((139, 241, 427, 333), .95) == timer:
            return (*cls.SLOTH_ENVY_QUESTION, int(stamp[1]) * 100 + int(stamp[2]))
        return None

    @staticmethod
    def _lust_gluttony_heading(result: object, scale: float) -> bool:
        # Two F10 illustrations share this 1440p layout. The joined line
        # reads .835–.877 at the three scales, its separate crop above .97.
        labels = {
            1.: ("茗必色欲/暴食有利",),
            .75: ("基必色欲/暴食有利", "基必色饮/暴食有利"),
            .5: ("茗必色欲/暴食有利",),
        }
        title = "让哪位罪人止前？" if scale == 1 else "让哪位罪人上前？"
        if (len(result.txts) != 2 or result.txts[0] not in labels.get(scale, ())
                or result.txts[1].replace("?", "？") != title or not .83 <= float(result.scores[0]) <= 1
                or not .92 <= float(result.scores[1]) <= 1):
            return False
        boxes = np.asarray(getattr(result, "boxes", None), dtype=float)
        if boxes.shape != (2, 4, 2) or not np.isfinite(boxes).all():
            return False
        bounds = np.column_stack((boxes.min(axis=1), boxes.max(axis=1))) / scale
        return bool(np.max(np.abs(bounds - [[223, 61, 650, 122], [279, 161, 566, 202]])) <= 10)


    @classmethod
    def _wrath_lust_heading(cls, result: object, scale: float, question: str) -> bool:
        step = question == cls.STEP_QUESTION[0]
        short = question == cls.WRATH_QUESTION[0]
        if short and scale != 1:
            return False
        scores = getattr(result, "scores", ())
        compact = step and scale == .5 and result.txts[0] == "暴怒/色欲有利"
        if (len(scores) != 2 or not (.90 if compact else .85) <= float(scores[0]) <= 1
                or not (.90 if step else .95) <= float(scores[1]) <= 1):
            return False
        if step and not compact and result.txts[0] != "茗暴怒/色欲有利":
            return False
        boxes = np.asarray(getattr(result, "boxes", None), dtype=float)
        if boxes.shape != (2, 4, 2) or not np.isfinite(boxes).all():
            return False
        # Relative to the 860x297 heading crop on the 1440p question card.
        bounds = np.column_stack((boxes.min(axis=1), boxes.max(axis=1))) / scale
        affinity = [312, 68, 646, 114] if compact else [274, 59, 651, 124]
        title = [298, 161, 547, 201] if short else [279, 161, 566, 202]
        expected = np.array([affinity, title])
        return bool(np.max(np.abs(bounds - expected)) <= 14)

    @classmethod
    def _refracted_check(cls, screenshot, frame, result, question):
        """The two icons can split from or overlap the first affinity on 1440p F7 rolls."""
        from module.ocr import ocr

        boxes = np.asarray(result.boxes, dtype=float)
        if (boxes.shape != (3, 4, 2) or not np.isfinite(boxes).all()
                or not .95 <= float(result.scores[2]) <= 1 or not cls._lit_question_card(frame, 1)):
            return None
        bounds = np.column_stack((boxes.min(axis=1), boxes.max(axis=1)))
        if question == cls.ROSE_QUESTION[0]:
            pair = cls.ROSE_QUESTION[1]
            if (tuple(result.txts[:2]) != ("茗姆色", pair) or not 0 < float(result.scores[0]) <= .75
                    or not .95 <= float(result.scores[1]) <= 1):
                return None
            expected = [[225, 63, 373, 119], [349, 69, 645, 114], [203, 161, 643, 202]]
            # Invert only the independent crop to separate the dark second name.
            strip, minimum = 255 - frame[232:352, 1780:2120], .93
        else:
            pair = cls.SHADOW_QUESTION[1]
            if (tuple(result.txts[:2]) != ("婆"+pair, "12") or not .80 <= float(result.scores[0]) <= 1
                    or not 0 < float(result.scores[1]) <= .75):
                return None
            expected = [[273, 64, 647, 119], [239, 77, 274, 100], [223, 162, 623, 201]]
            strip, minimum = frame[225:360, 1788:2112], .95
        if np.max(np.abs(bounds - expected)) > 10:
            return None
        for area, text, score in ((strip, pair, minimum), (frame[325:460, 1630:2150], question, .95),
                                  (frame[235:324, 1176:1264], "REC", .95)):
            reading = ocr.run(area)
            if (tuple(reading.txts or ()) != (text,) or len(reading.scores or ()) != 1
                    or not score <= float(reading.scores[0]) <= 1):
                return None
        clock = cls.intro_clock(screenshot)
        return (question, pair, clock) if clock is not None else None

    @staticmethod
    def rose_narration(text):
        # Only a completed, twice-read narration can reach this check. The
        # two characters after 更为 are sometimes lost in the horizontal lines.
        return (text in ("近看，那荆棘更为狰狞，更为锋利。", "近看，那荆棘更为挣，更为锋利。", "近看，那荆棘更为，更为锋利。")
                or ("寄宿着血液的花瓣" in text and "茎上长满了锋利的棘刺" in text))

    @staticmethod
    def _paired_affinity_icons(result, scale, question):
        """Only the two icons left of the printed affinities may add OCR text."""
        words, scores = result.txts, result.scores
        if len(words) not in (2, 3) or not .95 <= float(scores[-1]) <= 1:
            return False
        boxes = np.asarray(result.boxes, dtype=float)
        if boxes.shape != (len(words), 4, 2) or not np.isfinite(boxes).all():
            return False
        if question == "让哪位罪人传话？":
            # The Pride badge can produce a single 业. Only its tight icon box
            # is exempt. REC, the printed pair and title are still read separately.
            bounds = np.column_stack((boxes.min(axis=1), boxes.max(axis=1)))
            expected = [[286, 71, 333, 110], [349, 69, 645, 115], [279, 161, 566, 202]]
            return (scale == 1 and len(words) == 3 and words[0] == "业" and .85 <= float(scores[0]) < .95
                    and words[1] == "忧郁/傲慢有利" and .95 <= float(scores[1]) <= 1
                    and np.max(np.abs(bounds - expected)) <= 10)
        # Coordinates relative to the heading crop. At 720p OCR joins the
        # icons and the affinity names. Both layouts still need a separate
        # reading of the names, the question and the REC indicator.
        x, y = (boxes[0] / scale).T
        if not (210 <= x.min() <= 240 and 48 <= y.min() <= 78 and 106 <= y.max() <= 130):
            return False
        if len(words) == 3:
            if question == "应该让谁来安慰它？":
                # The two icons read as 基业. Do not ignore a third token elsewhere on the card.
                bounds = np.column_stack((boxes.min(axis=1), boxes.max(axis=1))) / scale
                expected = [[224, 62, 339, 121], [351, 68, 645, 115], [260, 163, 585, 201]]
                return (words[0] == "基业" and 0 < float(scores[0]) <= .75
                        and words[1] == "色欲/傲慢有利" and .95 <= float(scores[1]) <= 1
                        and np.max(np.abs(bounds - expected)) <= 12)
            short = question in ("让谁来拥抱呢？", "应该让谁阅读？")
            if short:
                # In both captures the stray text is exactly over the two icons.
                # Keep the actual printed pair and the question in their own rows.
                bounds = np.column_stack((boxes[1:].min(axis=1), boxes[1:].max(axis=1))) / scale
                if np.max(np.abs(bounds - [[350, 69, 645, 114], [298, 161, 546, 203]])) > 12:
                    return False
            noise = ("必业", "茶茶") if short else ("沙业", "茶茶")
            return (325 <= x.max() <= 348 and words[0] in noise
                    and 0 < float(scores[0]) <= .75 and words[1] == "暴食/傲慢有利"
                    and .95 <= float(scores[1]) <= 1)
        if question == "应该让谁阅读？":
            bounds = np.column_stack((boxes.min(axis=1), boxes.max(axis=1))) / scale
            if np.max(np.abs(bounds - [[222, 56, 650, 120], [298, 160, 548, 202]])) > 12:
                return False
        return (question in ("让哪位罪人追击？", "应该让谁阅读？")
                and 635 <= x.max() <= 665 and words[0] == "必业暴食/傲慢有利"
                and .94 <= float(scores[0]) <= 1)

    @staticmethod
    def _lit_question_card(frame: np.ndarray, scale: float) -> bool:
        def crop(x1, y1, x2, y2):
            return frame[round(y1*scale):round(y2*scale), round(x1*scale):round(x2*scale)]

        # The title sits on a lit card with dark gutters. A pause dialog
        # leaves the text visible underneath but covers or dims the card.
        for x in (1532, 2200):
            if np.percentile(crop(x, 338, x+42, 378), 10) < 135:
                return False
        for x in (1402, 2320):
            if crop(x, 300, x+42, 340).max() >= 25:
                return False
        return True

    @classmethod
    def _glare_question(cls, result: object, frame: np.ndarray, scale: float) -> tuple | None:
        """Require the two printed fields and a position-aligned REC clock and lamp."""
        from module.ocr import ocr

        boxes = np.asarray(getattr(result, "boxes", None), dtype=float)
        if (len(result.txts) != 2 or boxes.shape != (2, 4, 2) or not np.isfinite(boxes).all()
                or not .95 <= float(result.scores[1]) <= 1 or not cls._lit_question_card(frame, scale)):
            return None
        merged = result.txts[0].startswith("必姿")
        heading = [224, 60, 650, 120] if merged else [351, 68, 645, 115]
        bounds = np.column_stack((boxes.min(axis=1), boxes.max(axis=1))) / scale
        if (np.max(np.abs(bounds - [heading, [298, 161, 546, 202]])) > 12
                or not (.82 if merged else .90) <= float(result.scores[0]) <= 1):
            return None

        def crop(x1, y1, x2, y2):
            part = frame[round(y1*scale):round(y2*scale), round(x1*scale):round(x2*scale)]
            if part.ndim == 3:
                part = cv2.cvtColor(part, cv2.COLOR_RGB2GRAY)
            return cv2.resize(part, (x2-x1, y2-y1)) if scale != 1 else part

        for rect, word, score in (((1630, 325, 2150, 460), cls.GLARE_QUESTION[0], .95),
                                  ((1785, 245, 2120, 349), cls.GLARE_QUESTION[1], .90)):
            label = ocr.run(crop(*rect))
            if (not label.txts or not label.scores or len(label.txts) != 1 or len(label.scores) != 1
                    or label.txts[0].replace("?", "？") != word or not score <= label.scores[0] <= 1):
                return None
        # High-pass the REC strip to remove glare. The two 1440p samples
        # score .64/.69 overall and at least .51 on every individual letter.
        def edges(patch):
            return patch - cv2.GaussianBlur(patch, (0, 0), 2.)

        strip = edges(crop(1080, 210, 1300, 350).astype(np.float32))
        ref = edges(cv2.resize(np.asarray(cls.REC_LETTERS, np.float32), (51, 23), interpolation=cv2.INTER_CUBIC))
        _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(strip, ref, cv2.TM_CCOEFF_NORMED))
        if score < .62 or not 95 <= x <= 121 or not 41 <= y <= 67:
            return None
        hit = strip[y:y+23, x:x+51]
        for i in (0, 17, 35):
            if not cv2.matchTemplate(hit[:, i:i+16], ref[:, i:i+16], cv2.TM_CCOEFF_NORMED)[0, 0] >= .50:
                return None
        # Compensate for the whole monitor shaking. Mere translation must
        # not make a static timer look like a page ready for advancement.
        dx, dy = x-102, y-61
        if (crop(273+dx, 242+dy, 400+dx, 322+dy) > 215).mean() < .50:
            return None
        timer = crop(340+dx, 270+dy, 382+dx, 296+dy)
        lamp = crop(1126+dx, 275+dy, 1182+dx, 296+dy)
        return (*cls.GLARE_QUESTION, (timer.copy(), lamp.copy()))

    @classmethod
    def _sinner_intro_pair(cls, frame, scale, question, affinity):
        """Verify a two-affinity check before any portraits have appeared."""
        from module.ocr import ocr

        if not cls._lit_question_card(frame, scale):
            return None

        def crop(x1, y1, x2, y2):
            return frame[round(y1*scale):round(y2*scale), round(x1*scale):round(x2*scale)]

        def label(box, *, wrath=False):
            result = ocr.run(crop(*box))
            # On F2/F4/F13 scanlines join 忧 to the background. A weak
            # lookalike is never a match. Re-read a wider strip independently.
            if (wrath and result.txts is not None and tuple(result.txts) == ("暴怒/优郁有利",)
                    and result.scores is not None and len(result.scores) == 1
                    and .90 <= float(result.scores[0]) < .95):
                patch = crop(1785, 245, 2120, 349)
                if scale == .5:
                    patch = cv2.resize(crop(1780, 220, 2136, 362), (356, 142), interpolation=cv2.INTER_CUBIC)
                result = ocr.run(patch)
            if (result.txts is None or result.scores is None or len(result.txts) != 1 or len(result.scores) != 1
                    or not .95 <= float(result.scores[0]) <= 1):
                return ""
            return str(result.txts[0]).strip().replace("?", "？")

        triple = (question, affinity) == cls.TRIPLE_QUESTION
        paired_icons = question in cls.PAIRED_ICON_QUESTIONS or question == cls.STEP_QUESTION[0]
        # The flashing dot on this page can read as an extra O.
        rec_box = (1176, 235, 1264, 324) if paired_icons or triple else (1160, 244, 1270, 319)
        if label(rec_box) != "REC" or label((1630, 325, 2150, 460)) != question:
            return None
        if triple:
            # The ordinary two-name crop cuts off both ends of this line.
            return affinity if label((1750, 230, 2228, 360)) == affinity else None
        pair_box = (1792, 238, 2120, 343) if paired_icons else (1785, 245, 2120, 349)
        if (question, affinity) in (cls.WRATH_QUESTION, ("应该让谁完成？", "暴食/忧郁有利")):
            # The standard crop includes a scanline that can turn 忧 into 优.
            pair_box = (1788, 248, 2110, 344)
        clean = label(pair_box, wrath=(question, affinity) == cls.WRATH_QUESTION).replace(" ", "")
        sin = r"(?:暴怒|色欲|怠惰|暴食|忧郁|傲慢|嫉妒)"
        if not re.fullmatch(f"{sin}/{sin}有利", clean) or not affinity.replace(" ", "").endswith(clean):
            return None
        return clean

    @staticmethod
    def _obscured_recording(frame, scale):
        from module.ocr import ocr

        def crop(x1, y1, x2, y2):
            patch = frame[round(y1*scale):round(y2*scale), round(x1*scale):round(x2*scale)]
            return cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY) if patch.ndim == 3 else patch

        timer = crop(273, 242, 400, 322)
        if (timer > 215).mean() < .50:
            return None
        try:
            for area, choices in (
                ((1160, 244, 1270, 319), {"REC"}),
                ((153, 242, 273, 322), {"00:00", "00:0"}),
                ((1785, 245, 2120, 349), {"忧郁/傲慢有利"}),
            ):
                result = ocr.run(crop(*area))
                if (result.txts is None or result.scores is None or len(result.txts) != 1
                        or len(result.scores) != 1 or not .95 <= result.scores[0] <= 1
                        or str(result.txts[0]).replace(" ", "") not in choices):
                    return None
        except (AttributeError, TypeError, ValueError, RuntimeError, cv2.error):
            return None
        return timer.copy(), crop(1120, 255, 1180, 306).copy()

    @classmethod
    def _teaching_motion(cls, frame, scale, *, question=False, story=False):
        """Sunlight hides the last digits. Require the REC label and two independent moving regions."""
        from module.ocr import ocr

        def crop(x1, y1, x2, y2):
            patch = frame[round(y1*scale):round(y2*scale), round(x1*scale):round(x2*scale)]
            return cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY) if patch.ndim == 3 else patch

        def matches(area, expected, limit=1, confidence=.95):
            read = ocr.run(crop(*area))
            return (read.txts is not None and read.scores is not None
                    and 1 <= len(read.txts) == len(read.scores) <= limit
                    and all(confidence <= float(s) <= 1 for s in read.scores)
                    and "".join(read.txts).replace(" ", "").replace("？", "?") == expected.replace(" ", ""))

        if not .70 <= (crop(273, 242, 400, 322) > 215).mean() <= .90:
            return None
        if not story:
            if (any(np.percentile(crop(x, 338, x+42, 378), 10) < 135 for x in (1532, 2200))
                    or any(crop(x, 300, x+42, 340).max() >= 25 for x in (1402, 2320))
                    or not matches((1810, 245, 2055, 349), cls.TEACHING_QUESTION[1])):
                return None
            if question:
                box = (1496, 338, 2270, 448) if scale == 1 else (1495, 332, 2275, 447)
                if not matches(box, cls.TEACHING_QUESTION[0], 4, .90):
                    return None
        if not matches((1169, 242, 1268, 320), "REC"):
            return None
        return crop(153, 242, 308, 322).copy(), crop(1155, 248, 1178, 290).copy()

    @classmethod
    def _prayer_motion(cls, frame, scale, *, question=False):
        """The arch obscures the timer. Require the exact page, REC and two moving patches."""
        from module.ocr import ocr

        def crop(x1, y1, x2, y2):
            patch = frame[round(y1*scale):round(y2*scale), round(x1*scale):round(x2*scale)]
            return cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY) if patch.ndim == 3 else patch

        def matches(box, words):
            result = ocr.run(crop(*box))
            return (result.txts is not None and result.scores is not None
                    and tuple(str(w).replace(" ", "").replace("?", "？") for w in result.txts) == words
                    and len(result.scores) == len(words) and all(.95 <= float(s) <= 1 for s in result.scores))

        timer = crop(273, 242, 400, 322)
        if not .55 <= (timer > 215).mean() <= .69:
            return None
        try:
            if (not matches((1169, 242, 1268, 320), ("REC",))
                    or not matches((1785, 245, 2120, 349), (cls.PRAYER_QUESTION[1],))):
                return None
            if question:
                if (any(np.percentile(crop(x, 338, x+42, 378), 10) < 135 for x in (1532, 2200))
                        or any(crop(x, 300, x+42, 340).max() >= 25 for x in (1402, 2320))
                        or not matches((1630, 325, 2150, 460), (cls.PRAYER_QUESTION[0],))):
                    return None
            elif (not matches((1500, 785, 1647, 914), ("10",))
                  or not matches((129, 645, 1313, 876), cls.PRAYER_LINES)):
                return None
        except (AttributeError, TypeError, ValueError, RuntimeError, cv2.error):
            return None
        return timer.copy(), crop(1155, 248, 1178, 290).copy()

    @staticmethod
    def _recording_changed(before, after):
        return (isinstance(before, tuple) and isinstance(after, tuple) and len(before) == len(after) == 2
                and all(a.shape == b.shape and 2.0 <= cv2.absdiff(a, b).mean() <= 20.0 for a, b in zip(before, after)))

    @classmethod
    def question_advanced(cls, previous, current):
        if previous[:2] != current[:2]:
            return False
        before, after = previous[2], current[2]
        if previous[1] in {"teaching_story", "chicken_debate"}:
            return (len(previous) == len(current) == 4 and (previous[3] or current[3])
                    and cls._recording_changed(before, after))
        if previous[0] == cls.PERMIT_QUESTION:
            return previous[1] in cls.PERMIT_AFFINITIES and cls._permit_moved(before, after)
        if previous[:2] == cls.INTERCOM_QUESTION:
            return type(before) is int and type(after) is int and 0 < after - before <= 300
        if type(before) is int and type(after) is int:
            return after > before
        return (previous[:2] in (("让谁去交谈？", "忧郁/傲慢有利"), cls.TEACHING_QUESTION, cls.HUNTER_QUESTION,
                                 cls.PRAYER_QUESTION, cls.SLOTH_ENVY_QUESTION, cls.GLARE_QUESTION,
                                 cls.PRIDE_QUESTION, cls.STONE_QUESTION, cls.POLE_QUESTION, cls.FAIRY_CHOICE)
                and cls._recording_changed(before, after))

    @staticmethod
    def _single_affinity_heading(frame, scale, *, child=False, needle=False, single="色欲有利"):
        from module.ocr import ocr

        # The English line can be split at spaces. Require every fragment,
        # including the question mark, and re-read the Chinese affinity.
        title = ((1580, 338, 2180, 448), "Whowillhelpthechild？", 3, .90) if child else (
            (1630, 325, 2150, 460), "让哪位罪人上前？", 1, .95)
        if needle:
            title = ((1580, 325, 2180, 460), EventHandling.NEEDLE_QUESTION[0], 1, .95)
        envy = single == "嫉妒有利"
        small = envy and scale == .5
        pair_box = (1806, 225, 2035, 364) if small else (1810, 245, 2055, 349)
        fields = [title, (pair_box, "傲慢有利" if child else single, 1, .95)]
        if envy:
            fields.append(((1176, 235, 1264, 324), "REC", 1, .95))
        for box, expected, limit, confidence in fields:
            x1, y1, x2, y2 = (round(x*scale) for x in box)
            patch = frame[y1:y2, x1:x2]
            if small and box == pair_box:
                patch = cv2.resize(patch, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            read = ocr.run(patch)
            if (read.txts is None or read.scores is None or not 1 <= len(read.txts) == len(read.scores) <= limit
                    or not all(confidence <= float(score) <= 1 for score in read.scores)
                    or "".join(map(str, read.txts)).replace(" ", "").replace("?", "？") != expected):
                return False
        return True

    @staticmethod
    def _chicken_debate(frame: np.ndarray, scale: float, triangle: bool) -> tuple | None:
        """The F2 debate fills eight lines. Its final line is below the usual story crop."""
        from module.ocr import ocr

        def region(x: int, y: int, right: int, bottom: int) -> np.ndarray:
            patch = frame[round(y*scale):round(bottom*scale), round(x*scale):round(right*scale)]
            return cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY) if patch.ndim == 3 else patch

        # On the two completed frames the last line spans x=156..693 at 1440p.
        ink = np.flatnonzero((region(139, 1010, 1196, 1043) > 120).any(axis=0))
        if not ink.size or abs(ink[0] / scale - 17) > 4 or abs(ink[-1] / scale - 554) > 5:
            return None
        text = ocr.run(region(139, 642, 1196, 1054))
        if (text.txts is None or text.scores is None or len(text.txts) != 8 or len(text.scores) != 8
                or not all(.95 <= float(s) <= 1 for s in text.scores)):
            return None
        lines = tuple(str(t).strip().strip("“”") for t in text.txts)
        if (lines[:2] != ("几个人挡住了前进的路线。", "他们坐在桌前，互相大声争吵着。")
                or lines[3] != "这就是鸡肉存在的意义！" or lines[-2:] != ("两个人同时转身看向了过来。", "嘿，那边的！告诉我们哪个更好！")
                or not re.fullmatch(r"[一-鿿，。！…]{100,160}", "".join(lines))
                or any(k in "".join(lines) for k in ("是否", "确认", "取消", "放弃", "购买", "消耗", "退出", "选择"))):
            return None
        lamp = ocr.run(region(1169, 242, 1268, 320))
        if (lamp.txts is None or tuple(lamp.txts) != ("REC",) or lamp.scores is None
                or len(lamp.scores) != 1 or not .95 <= float(lamp.scores[0]) <= 1):
            return None
        # Glare hides the final digits on one frame. Require motion in both regions
        # plus a visible page cue in at least one of two adjacent readings.
        motion = (region(273, 242, 400, 322).copy(), region(1120, 255, 1180, 306).copy())
        return "".join(lines), "chicken_debate", motion, triangle

    @classmethod
    def _finished_narration(cls, screenshot, frame, scale, *, teaching=False):
        """Check a finished page before the caller verifies it again on a later frame."""
        from module.ocr import ocr

        def crop(x1, y1, x2, y2):
            return frame[round(y1 * scale):round(y2 * scale), round(x1 * scale):round(x2 * scale)]

        if crop(1400, 185, 2390, 1100).max() >= 20:
            return None
        triangle = cls._page_marker(crop(1210, 990, 1250, 1026))
        if triangle is None:
            return None
        if not teaching and (debate := cls._chicken_debate(frame, scale, triangle)):
            return debate
        # The chicken dance page ends with six dots. Its triangle blinks.
        # Its REC timer kept running for 30s and returning to the lobby
        # restarted the same page. Never generalize this to unfinished text.
        ellipsis = cls._dance_ellipsis(crop(563, 905, 622, 955))
        if not triangle and not teaching:
            if not ellipsis and not cls._needle_layout(crop(139, 666, 1196, 1010)):
                return None
        panel = crop(139, 642, 1196, 1010)
        if panel.ndim == 2:
            panel = cv2.cvtColor(panel, cv2.COLOR_GRAY2RGB)
        result = ocr.run(panel)
        words, scores = getattr(result, "txts", None), getattr(result, "scores", None)
        if (words is None or scores is None or not 1 <= len(words) == len(scores) <= 6
                or not all(.90 <= float(score) <= 1 for score in scores)):
            return None
        lines = tuple(str(word).strip() for word in words)
        text = "".join(lines)
        if teaching:
            # The two observed panels end in a period, with no choice on the right.
            compact = text.replace(" ", "")
            if (len(lines) != 4 or not re.fullmatch(r"[A-Za-z,.;]{145,230}", compact)
                    or not ((compact.startswith("Theslightfriction") and compact.endswith("pindownasmist."))
                            or (compact.startswith("Theweaponisstill") and compact.endswith("anyonecouldread.")))):
                return None
            motion = cls._teaching_motion(frame, scale, story=True)
            return (compact, "teaching_story", motion, triangle) if motion is not None else None
        if ellipsis:
            if (len(words) != 6 or min(map(float, scores)) < .95
                    or not re.fullmatch(
                        r"闪耀的灯光照射着一片嘈杂的地方。似乎正在举办一场鸡群的舞会这是探戈啊。"
                        r"看着它们那像是跳舞又像是摔跤?的动作，注意到其中一只鸡身上流出了酱汁。它似乎并没有注意到这一点",
                        text)):
                return None
        elif not triangle:
            if lines != cls.NEEDLE_LINES or min(map(float, scores)) < .95:
                return None
        elif (not re.fullmatch(r"[一-鿿，。、“”…！]{10,160}[。！”]", text)
                or any(k in text for k in ("是否", "确认", "取消", "放弃", "购买", "消耗", "退出", "选择"))):
            return None
        clock = cls.intro_clock(screenshot)
        return (text, "narration", clock) if clock is not None else None

    @classmethod
    def teaching_story(cls, image):
        if not isinstance(image, Image.Image) or image.height < 720 or cls.event_timer_region(image) is None:
            return None
        scale = image.height / 1440
        if np.asarray(image.crop(tuple(round(x * scale) for x in (22, 298, 71, 348)))).max() >= 20:
            return None
        try:
            return cls._finished_narration(image, np.asarray(image), scale, teaching=True)
        except (AttributeError, TypeError, ValueError, RuntimeError, cv2.error):
            return None

    @staticmethod
    def _page_marker(arrow):
        """True for the triangle, False for its dark phase, None for another shape."""
        if arrow.ndim == 3:
            arrow = cv2.cvtColor(arrow, cv2.COLOR_RGB2GRAY)
        mask = cv2.resize(arrow, (40, 36)) > 150
        if not mask.any():
            return False
        y, x = np.indices(mask.shape)
        expected = (y >= 6) & (y < 30) & (np.abs(x - 19.5) <= (30 - y) * .6)
        # Pixel rounding at 1080p can move the cue vertically by one row.
        if min(np.count_nonzero(mask ^ np.roll(expected, dy, axis=0)) for dy in (0, -1, 1)) <= 70:
            return True
        return None

    @classmethod
    def _printed_roll(cls, image: Image.Image, panel: object) -> _PrintedRoll | None:
        """Recognize complete narration even when the flashing triangle is absent."""
        from module.ocr import ocr

        words = tuple(panel.txts) if panel.txts is not None else ()
        failed = words == ("判定值", "结果", "判定失败")
        # Amber F4: the arrow merged with the dark 4. Never convert 1H to 14;
        # the binarized crop and both glyph shapes must establish the number.
        bird = words in (("判定值", "结果", "1H", "23", "判定成功"),
                         ("判定值", "结果", "14", "23", "判定成功"))
        if not failed and not bird and words != ("判定值", "结果", "11", "16", "判定成功"):
            return None
        frame = np.asarray(image.convert("L"))
        if (not cls._lit_question_card(frame, 1) or frame[1230:1345, 2090:2430].max() > 60
                or panel.scores is None or len(panel.scores) != len(words)
                or not all(.95 <= float(panel.scores[i]) <= 1 for i in (1, -1))
                or not .80 <= float(panel.scores[0]) <= 1
                or not failed and not (.70 <= float(panel.scores[2]) <= 1 and .95 <= float(panel.scores[3]) <= 1)):
            return None
        # 2560x1440 only. Check both labels and the outcome below the two columns.
        boxes = np.asarray(getattr(panel, "boxes", None), dtype=float)
        expected = [(134, 44), (619, 44), (365, 270)]
        if not failed:
            expected[2:2] = [(126, 118), (622, 117)]
        if (boxes.shape != (len(words), 4, 2) or not np.isfinite(boxes).all()
                or np.max(np.abs(boxes.mean(axis=1) - expected)) > 12):
            return None

        def read(patch: np.ndarray, count: int, minimum: float = .95) -> str:
            value = ocr.run(patch)
            if (value.txts is None or value.scores is None or len(value.txts) != count or len(value.scores) != count
                    or not all(minimum <= float(score) <= 1 for score in value.scores)):
                return ""
            return "".join(value.txts)

        def shapes(mask: np.ndarray) -> list[tuple[int, ...]]:
            stats = cv2.connectedComponentsWithStats(mask.astype(np.uint8))[2]
            return [tuple(row[:4]) for row in stats[1:] if row[4] > 25]

        # The dark result is only a few grey levels below the background (50–52).
        # Require its two enclosed holes as well as a separate OCR reading.
        right = frame[786:890, 2045:2220]
        ink = (right < 46) | (right > 65)
        digits = shapes(ink)
        layout = [(71, 14, 36, 80)] if failed else [(51, 11, 24, 80), (82, 11, 37, 80)]
        if bird:
            layout = [(46, 11, 37, 80), (89, 11, 38, 80)]
        if len(digits) != len(layout) or np.max(np.abs(np.subtract(digits, layout))) > 3:
            return None
        if failed:
            holes = shapes(~ink)[1:]
            if len(holes) != 2 or np.max(np.abs(np.subtract(holes, [(86, 30, 7, 16), (86, 62, 7, 17)]))) > 2:
                return None
            # At its native width the narrow 8 reads as B. Keep the entire glyph.
            glyph = np.pad(right[9:99, 65:112] >= 45, ((10, 10), (25, 25)), constant_values=True)
            score = read(cv2.resize(glyph.astype(np.uint8) * 255, None, fx=1.8, fy=1), 1)
        else:
            score = read(frame[783:912, 2030:2206], 1)
        left = cv2.threshold(frame[785:913, 1500:1647], 61, 255, cv2.THRESH_BINARY)[1]
        # Exclude the card outline at the left and bottom.
        strokes = shapes(left[:100, 26:] > 0)
        pair = [(51, 15, 20, 76), (77, 15, 33, 76)] if bird else [(65, 14, 22, 77), (89, 14, 21, 77)]
        if len(strokes) != 2 or np.max(np.abs(np.subtract(strokes, pair))) > 3:
            return None
        threshold = read(left, 1)
        expected_pair = ("14", "23") if bird else ("11", "8" if failed else "16")
        if (threshold, score) != expected_pair:
            return None
        story = read(frame[645:1035, 129:1313], 1 if failed else 3 if bird else 2)
        if failed:
            if story.removesuffix("。") != "似乎有些不太确定。那只本以为是兔子的鸭子逃走了":
                return None
        elif story != (cls.BIRD_ENDING if bird else cls.BONE_ENDING):
            return None
        # Require the full REC time, including both changing digits.
        stamp = re.fullmatch(r"00:00:([0-5][0-9]):([0-9]{2})", read(frame[242:322, 153:424], 1, .90))
        if not stamp:
            return None
        return _PrintedRoll(threshold, score, int(stamp[1]) * 100 + int(stamp[2]), False)

    @classmethod
    def completed_roll(cls, image, *, teaching=False):
        """Read a completed check with the actual roll, never a projected range."""
        from module.ocr import ocr

        if not isinstance(image, Image.Image) or image.height < 720 or abs(image.width / image.height - 16 / 9) > .02:
            return None

        def crop(*box):
            return np.asarray(image.crop(tuple(round(n * image.height / 1440) for n in box)).convert("L"))

        if crop(22, 298, 71, 348).max() >= 20 or (crop(1980, 716, 2175, 817) > 184).mean() < .02:
            return None
        marker = cls._page_marker(crop(1210, 990, 1250, 1026))
        if marker is None:
            return None
        try:
            panel = ocr.run(crop(1510, 720, 2232, 1076))
            words, scores = panel.txts, panel.scores
            if not teaching and marker is False and image.size == (2560, 1440):
                printed = cls._printed_roll(image, panel)
                if printed is not None:
                    return printed
            prayer = None
            if (not teaching and words is not None and len(words) == 5 and words[-1] == "判定成功"
                    and words[2] in ("10 ", "10个")):
                # At 720p the arrow can join the threshold as 个. Only the
                # verified prayer narration and an independent 10 allow this.
                prayer = cls._prayer_motion(np.asarray(image), image.height / 1440)
                if prayer is None:
                    return None
                words = (*words[:2], "10", *words[3:])
            if teaching and words is not None:
                words = tuple(str(word).strip() for word in words)
                # At 720p the up arrow sometimes merges with the red 20.
                # Require an independent reading of the digits without that arrow.
                if image.height == 720 and len(words) == 5 and words[2] == "20A" and scores is not None:
                    field = cv2.resize(crop(1500, 785, 1647, 914), (147, 129))
                    number = ocr.run(cv2.threshold(field, 61, 255, cv2.THRESH_BINARY)[1])
                    if (tuple(number.txts or ()) != ("20",) or number.scores is None
                            or len(number.scores) != 1 or not .95 <= float(number.scores[0]) <= 1):
                        return None
                    words = (*words[:2], "20", *words[3:])
                    scores = (*scores[:2], number.scores[0], *scores[3:])
            if (words is None or scores is None or len(words) not in (4, 5) or len(scores) != len(words)
                    or words[1] != "结果" or words[-1] not in ("判定成功", "判定失败")
                    or not re.fullmatch("判定[阈闻阅闯阀]?值", words[0])
                    or not all(re.fullmatch("[1-9][0-9]?", s) for s in words[2:-1])
                    or not all(.95 <= float(scores[i]) <= 1 for i in (1, -2, -1))):
                return None
            failed = words[-1] == "判定失败"
            if failed:
                # A failed check needs both printed numbers in their original
                # columns. Do not infer a missing threshold or advance a lesson.
                if teaching or len(words) != 5 or not .95 <= float(scores[2]) <= 1:
                    return None
                boxes = np.asarray(panel.boxes)
                if boxes.shape != (5, 4, 2):
                    return None
                (lx, ly), (rx, ry) = boxes[2:4].mean(axis=1) * 1440 / image.height
                if not (50 <= lx <= 170 and 560 <= rx <= 680 and 78 <= ly <= 165 and 78 <= ry <= 165):
                    return None
            if len(words) == 5:
                if prayer is None and not .80 <= float(scores[2]) <= 1:
                    return None
                threshold = words[2]
            else:
                # A dark purple threshold can disappear in grayscale. Only
                # re-read it if the remaining number is in the roll column.
                boxes = np.asarray(panel.boxes)
                if boxes.shape != (4, 4, 2):
                    return None
                x, y = boxes[2].mean(axis=0) * 1440 / image.height
                if not (560 <= x <= 680 and 78 <= y <= 165):
                    return None
                field = cv2.resize(crop(1500, 785, 1647, 914), (147, 129))
                if not (field[:, 85:] > 61).any():
                    return None
                left = ocr.run(cv2.threshold(field, 61, 255, cv2.THRESH_BINARY)[1])
                if (left.txts is None or left.scores is None or len(left.txts) != 1 or len(left.scores) != 1
                        or not .95 <= float(left.scores[0]) <= 1 or not re.fullmatch("[1-9][0-9]?", left.txts[0])):
                    return None
                threshold = left.txts[0]
            if (int(words[-2]) < int(threshold)) != failed:
                return None
            if teaching:
                # Only after the exact teaching prompt. This result has no
                # page triangle. Never touch the subsequent Continue panel.
                if crop(2090, 1230, 2430, 1345).max() > 140:
                    return None
                motion = cls._teaching_motion(np.asarray(image), image.height / 1440)
                return (threshold, words[-2], motion, marker) if motion is not None else None
        except (AttributeError, TypeError, ValueError, RuntimeError, cv2.error):
            return None
        clock = prayer if prayer is not None else cls.intro_clock(image, result=True)
        if clock is None and not failed and threshold == "10":
            clock = cls._prayer_motion(np.asarray(image), image.height / 1440)
        return (threshold, words[-2], clock, marker) if clock is not None else None

    @classmethod
    def roll_advanced(cls, previous, current, *, teaching=False):
        if previous[:2] != current[:2]:
            return False
        if isinstance(previous, _PrintedRoll) or isinstance(current, _PrintedRoll):
            # Two full matching final pages and advancing REC, never a mixed pair.
            return (not teaching and isinstance(previous, _PrintedRoll) and isinstance(current, _PrintedRoll)
                    and 0 < current.clock - previous.clock <= 100)
        if teaching:
            return cls._recording_changed(previous[2], current[2])
        if not (current[3] or previous[3]):
            return False
        if type(previous[2]) is int and type(current[2]) is int:
            return 0 < current[2] - previous[2] <= 300
        return previous[0] == "10" and cls._recording_changed(previous[2], current[2])

    @staticmethod
    def _needle_layout(patch):
        """Avoid another OCR pass except on the two complete lines of the needle page."""
        if patch.ndim == 3:
            patch = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
        mask = cv2.resize(patch, (1057, 344)) > 130
        if mask[98:].any():
            return False
        for line, end in ((mask[:52], 674), (mask[52:98], 742)):
            ink = np.flatnonzero(line.any(axis=0))
            if not ink.size or abs(ink[0] - 17) > 3 or abs(ink[-1] - end) > 3:
                return False
        return True

    @staticmethod
    def _dance_ellipsis(patch):
        if patch.ndim == 3:
            patch = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
        mask = cv2.resize(patch, (59, 50)) > 109
        if mask[:30].any() or mask[37:].any():
            return False
        edges = np.diff(np.r_[0, mask.any(axis=0).astype(int), 0])
        starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        return (len(starts) == 6 and np.all(np.abs(starts - np.arange(3, 49, 9)) <= 2)
                and np.all((ends - starts >= 2) & (ends - starts <= 5)))

    @staticmethod
    def _hug_clock(frame: np.ndarray) -> int | None:
        """A faint 号 below the clock must disappear on a separate full timestamp read."""
        from module.ocr import ocr

        timer = frame[242:322, 153:424]
        if timer.max() < 80:
            return None
        if timer.ndim == 2:
            timer = cv2.cvtColor(timer, cv2.COLOR_GRAY2RGB)
        result = ocr.run(timer)
        boxes = np.asarray(getattr(result, "boxes", None), dtype=float)
        if (len(result.txts or ()) != 2 or result.txts[1] != "号" or len(result.scores or ()) != 2
                or not .95 <= float(result.scores[0]) <= 1 or not 0 < float(result.scores[1]) <= .75
                or boxes.shape != (2, 4, 2) or not np.isfinite(boxes).all()):
            return None
        bounds = np.column_stack((boxes.min(axis=1), boxes.max(axis=1)))
        if np.max(np.abs(bounds - [[27, 25, 218, 56], [243, 62, 259, 75]])) > 6:
            return None
        stamp = re.fullmatch(r"00:00:([0-5][0-9]):([0-9]{2})", result.txts[0])
        if not stamp:
            return None
        strip = frame[219:324, 140:391]
        clean = ocr.run(cv2.cvtColor(strip, cv2.COLOR_GRAY2RGB) if strip.ndim == 2 else strip)
        if (tuple(clean.txts or ()) != (stamp[0],) or len(clean.scores or ()) != 1
                or not .95 <= float(clean.scores[0]) <= 1):
            return None
        return int(stamp[1]) * 100 + int(stamp[2])

    @staticmethod
    def _gift_clock(frame: np.ndarray, scale: float, *, heading: object | None = None) -> int | None:
        from module.ocr import ocr

        def token(left, top, right, bottom, minimum):
            patch = frame[round(top * scale):round(bottom * scale), round(left * scale):round(right * scale)]
            if patch.ndim == 2:
                patch = cv2.cvtColor(patch, cv2.COLOR_GRAY2RGB)
            result = ocr.run(patch)
            if (result.txts is not None and result.scores is not None and len(result.txts) == len(result.scores) == 1
                    and minimum <= float(result.scores[0]) <= 1):
                return str(result.txts[0]).strip()
            return ""

        try:
            if token(1160, 244, 1270, 319, .95) != "REC":
                return None
            stamp = re.fullmatch(r"([0-5][0-9])\.([0-9]{2})", token(270, 243, 408, 322, .80))
            if not stamp and heading is not None:
                # Snow obscures the fixed prefix. The alternate crop must
                # recover all four changing digits, never complete a partial time.
                boxes = np.asarray(getattr(heading, "boxes", None), dtype=float)
                if (len(heading.txts) != 2 or boxes.shape != (2, 4, 2) or not np.isfinite(boxes).all()
                        or not .90 <= float(heading.scores[0]) <= 1 or not .95 <= float(heading.scores[1]) <= 1):
                    return None
                bounds = np.column_stack((boxes.min(axis=1), boxes.max(axis=1))) / scale
                if np.max(np.abs(bounds - [[280, 63, 648, 118], [241, 161, 604, 201]])) > 12:
                    return None
                if not EventHandling._lit_question_card(frame, scale):
                    return None
                if (token(1785, 245, 2120, 349, .90) != "怠情/暴食有利"
                        or token(1630, 325, 2150, 460, .95).replace("?", "？") != "让哪位罪人带上礼物？"):
                    return None
                stamp = re.fullmatch(r"([0-5][0-9])[:.]([0-9]{2})", token(269, 248, 419, 315, .80))
            return int(stamp[1]) * 100 + int(stamp[2]) if stamp else None
        except (AttributeError, TypeError, ValueError, RuntimeError, cv2.error):
            return None

    @staticmethod
    def check_result_visible(controller) -> bool:
        scale = cfg.set_win_size / 1440
        box = tuple(round(v * scale) for v in (1545, 934, 2223, 1066))
        return controller.get_text_from_screenshot(box) in (["判定成功"], ["判定失败"])

    @classmethod
    def check_continue_visible(cls, controller) -> bool:
        # When the result finishes playing, SKIP and the empty portrait
        # disappear. A generic Continue button alone is not an event.
        if not controller.find_element("event/continue_assets.png", model="clam", threshold=0.90):
            return False
        scale = cfg.set_win_size / 1440
        box = tuple(round(v * scale) for v in (2090, 1196, 2446, 1383))
        if controller.get_text_from_screenshot(box) != ["继续"]:
            return False
        return cls.check_result_visible(controller) or cls._gift_result_visible(controller, scale)

    @staticmethod
    def _gift_result_visible(controller, scale):
        # A direct gift has no sinner check. The pause overlay can leave the
        # Continue button visible, but dims the title and covers the receipt.
        image = getattr(controller, "screenshot", None)
        if not isinstance(image, Image.Image) or image.size != (round(2560 * scale), round(1440 * scale)):
            return False
        title = tuple(round(v * scale) for v in (1396, 185, 1679, 316))
        ink = np.asarray(image.crop(title).convert("L"))
        if np.count_nonzero(ink > 180) < .02 * ink.size or controller.get_text_from_screenshot(title) != ["结果"]:
            return False
        box = tuple(round(v * scale) for v in (1371, 578, 2328, 735))
        lines = controller.get_text_from_screenshot(box)
        if not lines or len(lines) != 1:
            return False
        text = str(lines[0]).replace(" ", "")
        return bool(re.fullmatch(r"获得E\.G\.O饰品[一-鿿·]{2,18}[！!]", text)
                    and not any(k in text for k in ("确认", "是否", "购买", "消耗", "放弃", "取消")))

    def decision_event_handling(self) -> bool:
        """选择成功率最高的罪人；模板和 OCR 都失败时仍能安全轮换兜底。"""
        now = time.monotonic()
        if not self._can_retry(now):
            return False

        # 该方法只在“选择罪人进行判定”特征已命中后调用，因此可以使用稍低的
        # 专用阈值，兼容 MuMu 缩放后落在默认 0.8 临界线下方的彩色成功率文字。
        # 彩色截图 → 罪人区域内红色（低/极低）涂黑 → 转灰度 → 找极高/高/一般，
        # 这样very low不会再被灰度匹配误判成极高。
        if auto.take_screenshot(gray=False) is not None:
            frame = np.array(auto.screenshot)
            if (bbox_img := ImageUtils.load_image("event/all_sinner_bbox.png")) is not None:
                black_out_red(frame, ImageUtils.get_bbox(bbox_img))
            auto.screenshot = Image.fromarray(frame).convert("L")
            if self._click_first_hit(self.SUCCESS_LEVEL_ASSETS, now):
                return True

        # 极高/高/一般三档都没命中：重新截屏（不再处理红色部分），按原流程找低/极低
        auto.take_screenshot()
        if self._click_first_hit(self.WARN_LEVEL_ASSETS, now):
            return True

        return self.decision_event_handling_ocr(now=now)

    def _click_first_hit(self, assets, now: float) -> bool:
        for asset in assets:
            if best_option := auto.find_element(asset, threshold=self.SUCCESS_LEVEL_THRESHOLD):
                auto.mouse_action_with_pos(best_option)
                self.last_action_time = now
                self.fallback_offset = 0
                return True
        return False

    def decision_event_handling_ocr(self, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        if not self._can_retry(now):
            return False

        order = 0
        try:
            ocr_data = auto.find_text_element("", only_text=True)
            levels = extract_levels(ocr_data or [])
            order = next(
                (levels.index(level) for level in self.SUCCESS_LEVEL_PRIORITY if level in levels),
                0,
            )
            if not levels:
                log.debug("OCR未识别到事件成功率，轮换点击底部罪人作为兜底")
        except Exception as e:
            msg = f"OCR识别事件成功率失败，错误信息：{e}"
            log.debug(msg)

        scale = cfg.set_win_size / 1440
        sinner_index = (order + self.fallback_offset) % self.SINNER_COUNT
        target_sinner = [
            (150 + 140 * sinner_index) * scale,
            1300 * scale,
        ]
        auto.mouse_click(target_sinner[0], target_sinner[1])
        self.last_action_time = now
        self.fallback_offset = (self.fallback_offset + 1) % self.SINNER_COUNT
        return True

    def click_option_avoiding_unknown(self) -> bool:
        """小指良单通模式：事件选项出现“？？？”时，改为选择其它选项。"""
        unknown_pos = auto.find_element("event/unknown_event.png")
        if not unknown_pos:
            return False
        positions = auto.find_element(
            "event/select_first_option_assets.png",
            find_type="image_with_multiple_targets",
            threshold=0.75,
        )
        if not positions:
            return False
        # “？？？”标签画在所属选项按钮内部，按钮自上而下排列：
        # 所属按钮取标签上方最近的按钮（都不在上方时退回最近的），改选离标签最近的其它按钮
        above = [p for p in positions if p[1] <= unknown_pos[1]]
        owner = max(above, key=lambda p: p[1]) if above else min(positions, key=lambda p: abs(p[1] - unknown_pos[1]))
        others = [p for p in positions if p is not owner]
        target = min(others, key=lambda p: abs(p[1] - unknown_pos[1])) if others else owner
        log.info("小指良单通模式：跳过“？？？”选项，规避诅咒饰品")
        auto.mouse_click(target[0], target[1])
        return True


def black_out_red(frame_rgb, bbox):
    """把 bbox 内红色系像素（低/极低徽章）置黑，使其不再干扰金橙系等级匹配。

    只抹高饱和红（H≈1°，OpenCV 8bit H=角度/2 即 ≤4 或 ≥175）：金橙系徽章
    （极高/高/一般）H≈18~23°，不会被抹。bbox 外区域保持原样。
    """
    roi = frame_rgb[bbox[1] : bbox[3], bbox[0] : bbox[2]]
    hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
    red = ((hsv[:, :, 0] <= 4) | (hsv[:, :, 0] >= 175)) & (hsv[:, :, 1] >= 90)
    roi[red] = 0


def is_edit_distance_one(s1, s2):
    """检查两个字符串的编辑距离是否为1（允许插入、删除或替换一个字符）"""
    len1, len2 = len(s1), len(s2)
    if abs(len1 - len2) > 1:
        return False

    if len1 == len2:
        # 检查替换一个字符的情况
        diff = 0
        for c1, c2 in zip(s1, s2):
            if c1 != c2:
                diff += 1
                if diff > 1:
                    return False
        return diff == 1

    # 确保s1是较短的字符串
    if len1 > len2:
        s1, s2 = s2, s1
        len1, len2 = len2, len1

    # 检查插入/删除一个字符的情况
    i = j = 0
    while i < len1 and j < len2:
        if s1[i] == s2[j]:
            i += 1
        else:
            if j > i:  # 已经有过一次跳过
                return False
            j += 1  # 跳过s2中多余的字符
            continue
        j += 1

    # 如果最后还有剩余字符
    remaining = len2 - j
    return remaining <= 1


def extract_levels(data):
    """从OCR数据中提取级别信息，对"low"只进行精确匹配"""
    # 定义级别映射（区分精确匹配和模糊匹配）
    exact_match = {"low": "low"}
    fuzzy_match = {
        "veryhigh": "very high",
        "high": "high",
        "normal": "normal",
        "verylow": "very low",
    }

    levels = []

    for item in data:
        s = str(item).lower().replace(" ", "")  # 转为小写并移除空格

        i = 0
        while i < len(s):
            matched = False

            # 1. 先尝试精确匹配（特别是"low"）
            for level_str, level_name in exact_match.items():
                if s.startswith(level_str, i):
                    levels.append(level_name)
                    i += len(level_str)
                    matched = True
                    break

            if matched:
                continue

            # 2. 尝试模糊匹配（允许一位错误或缺失）
            for level_str, level_name in fuzzy_match.items():
                # 尝试不同长度的子串（原长度±1）
                for sub_len in [len(level_str) - 1, len(level_str), len(level_str) + 1]:
                    if sub_len <= 0 or i + sub_len > len(s):
                        continue

                    substr = s[i : i + sub_len]
                    if substr == level_str or is_edit_distance_one(substr, level_str):
                        levels.append(level_name)
                        i += sub_len
                        matched = True
                        break

                if matched:
                    break

            if not matched:
                i += 1  # 没有匹配，移动一个字符

    return levels
