"""Only stable read-only final rewards may close after the checkmark moves."""
from types import SimpleNamespace

import pytest
from PIL import Image

from scripts.ops import inspect_screen, mirror_credit
from scripts.ops.mirror_report import capture_receipt


@pytest.mark.parametrize("issue",[
    "valid", "delayed", "low", "other", "not_final", "background", "duplicate", "new_modal",
    "unsettled", "changed", "same", "lost", "unreadable", "unpaid", "wrong_total", "no_title", "other_entry",
])
def test_moved_final_receipt_is_read_only_until_reconfirmed(tmp_path,monkeypatch,issue):
    from tasks.mirror import mirror

    inst=object.__new__(mirror.Mirror)
    inst.floor=14 if issue=="not_final" else 15
    inst.entry_starlight=1018 if issue=="other_entry" else 1159
    frames=[Image.new("L",(2560,1440),i) for i in range(4)]
    current=(1233,941)
    clicked=[]
    offers=[]
    def find(name,**kw):
        assert name.endswith("/rewards_acquired_assets.png")
        if not kw.get("take_screenshot"):
            return (1200,941)
        next_shot=next(pictures)
        fake.screenshot=next_shot
        if issue=="lost" or (issue=="delayed" and next_shot is frames[1]):
            return None
        if issue=="background":
            return (2156,1181)
        if issue=="unsettled":
            return 1205+next_shot.getpixel((0,0))*10,941
        return current

    def ocr(shot,**kw):
        offers.append(shot.getpixel((0,0)))
        entries=[("探索完成",474,257), ("总进度",474,974), ("100%" if issue!="other" else "98%",470,1075),
                 ("15层[EXTREME]",471,843),("获得奖励",1281,502),("确认",1311,944)]
        if issue=="duplicate":
            entries.append(entries[-1])
        if issue=="unpaid":
            entries.append(("是否领取奖励？",1280,674))
        if issue=="new_modal":
            entries.append(("狂气",1170,684))
        if issue=="no_title":
            entries.pop(3)
        if issue=="wrong_total":
            entries.append(("=1",2026,975))
        if issue=="changed" and shot is not frames[1]:
            entries[4]=("通行证等级提升",1281,502)
        if issue=="unreadable":
            return []
        return [dict(text=t,cx=x,cy=y,score=.70 if issue=="low" else .99) for t,x,y in entries]

    pictures=iter([frames[1]]*3 if issue=="same" else frames[1:])
    fake=SimpleNamespace(screenshot=frames[0],find_element=find,sleep=lambda *_:None,
                         mouse_action_with_pos=lambda pos,**kw:clicked.append(pos) or True)
    monkeypatch.setattr(mirror,"auto",fake)
    monkeypatch.setattr(inspect_screen,"_run_ocr_on_image",ocr)
    inst.observe_receipt=lambda shot:capture_receipt(inst,tmp_path,shot)
    inst.review_moved_award=lambda first:mirror_credit.moved_award(inst,tmp_path,first,fake)
    ok=issue in ("valid","delayed")
    if ok:
        assert inst._dismiss_reward_receipt()
        assert not inst._claim_with_modules()
    else:
        with pytest.raises(mirror.cannotOperateGameError):
            inst._dismiss_reward_receipt()
    assert clicked==([current] if ok else [])
    assert (tmp_path/"reward_pending_total.png").exists() is ok
    assert not (tmp_path/"verified_reward.png").exists()
    if issue!="not_final" and issue!="other_entry":
        assert (tmp_path/"reward_shift_first.png").is_file()
    if ok:
        assert len(set(offers))>=2
