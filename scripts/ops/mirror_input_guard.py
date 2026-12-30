"""Short, read-only contention test on the isolated game X server only."""

from __future__ import annotations

import time

from scripts.ops import managed_display


def quiet(sample, *, clock=time.monotonic, wait=time.sleep):
    """Motion restarts a brief settling interval. An actual press yields this tick."""
    started = since = clock()
    previous = None
    for _ in range(20):
        position, pressed = sample()
        now = clock()
        if pressed or now - started > 1.5:
            return False
        if position != previous:
            previous, since = position, now
        elif now - since >= 0.3:
            return True
        wait(0.075)
    return False


def idle(display):
    if not managed_display.enabled() or display not in managed_display.DISPLAYS or not managed_display.matches(display):
        return False
    from Xlib import X
    from Xlib import display as x11
    from Xlib.error import ConnectionClosedError, DisplayError, XauthError, XError

    from module.automation.input_handlers.isolated_x11 import close_xlib_display_safely

    conn = None
    try:
        conn = x11.Display(display)
        root = conn.screen().root
        buttons = X.Button1Mask | X.Button2Mask | X.Button3Mask | X.Button4Mask | X.Button5Mask

        def sample():
            cursor = root.query_pointer()
            # Only a boolean busy signal. No key identities, grabs, or events on the host.
            busy = not cursor.same_screen or bool(cursor.mask & buttons) or any(conn.query_keymap())
            return (cursor.root_x, cursor.root_y), busy

        return quiet(sample) and managed_display.matches(display)
    except (OSError, RuntimeError, ConnectionClosedError, DisplayError, XauthError, XError, ValueError):
        return False
    finally:
        if conn is not None:
            close_xlib_display_safely(conn)


def require_idle(display, info):
    """The child owns the runner lock, but a user may have intervened since launch."""
    if any(info.get(k) for k in ("calendar_six", "crab_six", "noir_opening", "noir_deployment")) and not idle(display):
        from scripts.ops.mirror_recovery import RecoveryDenied

        raise RecoveryDenied("隔离窗口输入未空闲，保留原局")
