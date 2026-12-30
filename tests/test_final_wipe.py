"""A confirmed deployment wipe at an exhausted final boss allows no additional combat."""

from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw

from scripts.ops import mirror_wipe as wipe


def page():
    return Image.new("RGB", (2560, 1440), (55, 45, 35))


def labels():
    return [dict(text=t, cx=x, cy=y, score=0.99) for t, x, y in wipe.LABELS]


def chosen(first, row=0, *, active=True):
    im = first.copy()
    draw = ImageDraw.Draw(im)
    draw.rectangle((1260, 460 + row * 183, 1880, 590 + row * 183), fill=(225, 164, 60))
    if active:
        draw.rectangle((1110, 1020, 1445, 1084), fill=(221, 189, 142))
    return im


@pytest.mark.parametrize(
    "fault",
    [
        "ok",
        "retry",
        "accept",
        "none",
        "multiple",
        "dim",
        "enabled",
        "missing",
        "count",
        "floor",
        "shop",
        "weak",
        "moved",
        "duplicate",
    ],
)
def test_only_selected_return_without_retry_or_accepting_deaths(fault):
    first = page()
    second = chosen(first, {"retry": 1, "accept": 2}.get(fault, 0), active=fault != "dim")
    items = labels()
    if fault == "enabled":
        first = chosen(first)
    if fault == "none":
        second = first
    if fault == "multiple":
        second = chosen(second, 2)
    if fault == "missing":
        items.pop(0)
    if fault == "shop":
        items.append(dict(text="购买", cx=0, cy=0, score=0.99))
    if fault == "count":
        next(i for i in items if i["text"] == "6/12")["text"] = "0/12"
    if fault == "floor":
        next(i for i in items if i["text"] == "15/15")["text"] = "14/15"
    if fault == "weak":
        items[0]["score"] = 0.71
    if fault == "moved":
        items[0]["cy"] += 182
    if fault == "duplicate":
        items.append(items[0])
    assert wipe.selected(first, second, items) is (fault == "ok")


@pytest.mark.parametrize(
    "fault",
    [
        "ok",
        "expired",
        "not_final",
        "wrong_team",
        "missing_prior",
        "budget",
        "unverified",
        "other_game",
        "paid",
        "retry",
    ],
)
def test_deployment_loss_requires_both_limits_and_verified_noir(fault):
    from scripts.ops.mirror_noir_deployment import SIX

    marker = [2, 2, 11]
    info = dict(
        attempt=2,
        team=3,
        mode="endless_15f",
        preset="full_3",
        floor=15,
        last_wave_turn=marker,
        settlement_only=True,
        modules_before=52,
        entry_starlight=1253,
        interrupted_at=1001,
        started_at=750,
    )
    event = dict(
        deadline_kind="hard_limit",
        deadline_reached=True,
        hard_limit_remaining_sec=0,
        stalled=True,
        attempt_advances=3,
        last_wave_turn=marker,
        floor=15,
    )
    saved = dict(
        noir_six=dict(state="verified", floor=15, selected=SIX),
        max_floor=15,
        battle_events=[event],
        modules_before=52,
        entry_starlight=1253,
        outcome="stuck_battle_timeout",
        interrupted_at=1001,
        recovery=dict(floor=15, attempt=2, team=3, resumed_scene="battle"),
    )
    if fault == "retry":
        info["attempt"] = 1
    if fault == "expired":
        info["interrupted_at"] = 1
    if fault == "not_final":
        marker[0] = 1
    if fault == "wrong_team":
        info["team"] = 2
    if fault == "missing_prior":
        saved.pop("recovery")
    if fault == "budget":
        event["hard_limit_remaining_sec"] = 60
    if fault == "unverified":
        saved["noir_six"]["state"] = "pending"
    if fault == "paid":
        saved["modules_after"] = 47
    assert wipe.exhausted(info, saved, 801 if fault == "other_game" else 1, 1100) is (fault == "ok")


@pytest.mark.parametrize("fault", ["ok", "moved", "retry", "changed", "already", "no_input"])
def test_wipe_goes_only_to_entry_and_requires_the_transition(monkeypatch, fault):
    from scripts.ops.mirror_recovery import RecoveryDenied

    first = page()
    second = chosen(first, 1 if fault == "retry" else 0)
    items = labels()
    images = iter([first, second, first if fault == "changed" else second])
    actions = []
    evidence = []
    monkeypatch.setattr(wipe, "_run_ocr_on_image", lambda *a, **k: items)
    monkeypatch.setattr(wipe, "idle", lambda d: fault != "moved")

    def send(k, pos):
        actions.append((k, pos))
        if fault == "no_input":
            raise RecoveryDenied("refused")

    control = SimpleNamespace(
        frame=lambda: next(images),
        display=":2",
        auto=SimpleNamespace(sleep=lambda d: None),
        history=["wipe_entry"] if fault == "already" else [],
        send=send,
        record=lambda k, shot: evidence.append(k),
    )
    if fault == "ok":
        wipe.leave(control)
        assert actions == [("wipe_entry", (1405, 485)), ("wipe_confirm", (1330, 1053))]
    else:
        with pytest.raises(RecoveryDenied):
            wipe.leave(control)
        assert len(actions) <= 1
