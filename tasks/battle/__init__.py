from module.expert.battle_hooks import register_battle_hooks
from tasks.battle.battle import Battle

battle = Battle()
register_battle_hooks(
    on_defeat=lambda: setattr(battle, "fail_times", int(getattr(battle, "fail_times", 0)) + 1),
)
