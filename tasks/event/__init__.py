from module.expert.battle_hooks import register_battle_hooks
from tasks.event.event_handling import EventHandling

event_handling = EventHandling()
register_battle_hooks(
    on_decision_event=lambda: event_handling.decision_event_handling(),
    on_choice_event=lambda: bool(event_handling.click_option_avoiding_unknown()),
)
