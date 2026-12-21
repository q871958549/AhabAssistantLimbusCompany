from types import SimpleNamespace as NS

import numpy as np
import pytest

from tasks.mirror import mirror
from tasks.mirror import search_road as roads


@pytest.mark.parametrize('step', ['D', None])
@pytest.mark.parametrize('scene', ['hidden', 'no_exit', 'ordinary', 'unknown', 'stale', 'ambiguous'])
def test_every_deep_route_checks_before_enter(monkeypatch, step, scene):
    auto = roads.auto
    frame = np.zeros((1440, 2560), dtype=np.uint8)
    monkeypatch.setattr(auto, 'screenshot', frame)
    clicks, receipts, keys = [], [], []
    monkeypatch.setattr(roads.cfg, 'mirror_keyboard_simple_pathfinding', True)
    monkeypatch.setattr(roads.cfg, 'mirror_keyboard_navigation', True)
    monkeypatch.setattr(roads, 'sleep', lambda *_: None)
    monkeypatch.setattr(auto, 'sleep', lambda *_: None)
    monkeypatch.setattr(auto, 'mouse_to_blank', lambda **kw: None)
    monkeypatch.setattr(auto, 'key_press', keys.append)
    monkeypatch.setattr(auto, 'take_screenshot', lambda **kw: frame.copy())
    monkeypatch.setattr(auto, 'mouse_click', lambda x, y: clicks.append((x, y)) or True)
    monkeypatch.setattr(auto, 'click_element', lambda name, **kw: clicks.append('enter') or True)

    def find(name, **kw):
        if name.endswith('/enter_assets.png'):
            return (2200, 1084) if not clicks or scene == 'stale' else None
        return name.endswith('/legend_assets.png') and bool(clicks)

    monkeypatch.setattr(auto, 'find_element', find)
    monkeypatch.setattr(roads, 'plan_keyboard_step', lambda *a, **kw: step)
    labels = {'ordinary': ['常规遭遇战', '进入战斗'], 'unknown': [], 'no_exit': ['! HIDDEN !', '进入战斗'],
              'ambiguous': ['次元反转', '脱离', '脱离', '进入战斗']}.get(scene, ['次元反转区域', '脱离', '进入战斗'])
    boxes = [[[100, 60], [400, 90]], [[680, 760], [760, 810]], [[930, 760], [1020, 810]]]
    monkeypatch.setattr(mirror.ocr, 'run', lambda _: NS(txts=labels, boxes=boxes))
    actor = NS(floor=13, endless_mode=True, mirror_map=roads.MirrorMap(13, True),
               expert_advisor=NS(on_hidden_encounter=lambda **kw: receipts.append(kw),
                                 record_stage=lambda *a, **kw: None))
    result = mirror.Mirror.search_road(actor, map_alive=12)
    assert keys == ['down' if step else 'up']
    assert clicks == (['enter'] if scene == 'ordinary' else [(2000, 1087)] if scene in ('hidden', 'stale') else [])
    assert bool(result) == (scene == 'ordinary')
    assert len(receipts) == int(scene == 'hidden')


def test_hidden_warning_does_not_authorize_an_ambiguous_or_unrelated_button(monkeypatch):
    from tasks.mirror import node_entry
    frame = np.zeros((1440, 2560), np.uint8)
    for words, box in [
        (["HIDDEN", "脱离", "放弃"], [[680, 760], [760, 810]]),
        (["认知错误", "脱离", "进入战斗"], [[902, 760], [936, 810]]),
        (["次元反转", "脱离", "进入战斗"], None),
        (["未知警告", "脱离", "进入战斗"], [[680, 760], [760, 810]]),
    ]:
        reading = NS(txts=words, boxes=[[], box, []])
        monkeypatch.setattr(node_entry.ocr, "run", lambda _, r=reading: r)
        kind, target = node_entry._read(frame)
        assert kind != "normal" and target is None
