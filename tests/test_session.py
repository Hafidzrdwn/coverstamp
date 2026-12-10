from helpers import make_hand

from coverstamp.app import LiveSession
from coverstamp.config import AppConfig
from coverstamp.geometry import Rect
from coverstamp.triggers import TriggerMode

W, H = 1280, 720
TWO_HANDS = [make_hand((300, 200), 100), make_hand((900, 500), 100)]
ONE_HAND = [make_hand((300, 200), 100)]


def run(session: LiveSession, start: float, end: float, hands: list, fps: int = 30) -> None:
    for i in range(round((end - start) * fps) + 1):
        session.step(start + i / fps, hands, W, H)


def new_session(mode: str = "timer") -> LiveSession:
    cfg = AppConfig()
    cfg.trigger.mode = mode
    session = LiveSession(cfg)
    session.start(0.0)
    return session


def test_timer_stamps_first_cover_at_box() -> None:
    session = new_session()

    run(session, 0.0, 1.6, TWO_HANDS)

    assert [c.cover_id for c in session.stack.items] == ["c1"]
    assert session.stack.items[0].rect == Rect(300, 200, 600, 300)


def test_timer_due_with_one_hand_waits_instead_of_using_held_box() -> None:
    session = new_session()
    run(session, 0.0, 1.4, TWO_HANDS)

    run(session, 1.45, 1.7, ONE_HAND)

    assert session.stack.items == []
    assert session.hud_state(1.7).pending is True


def test_pending_stamp_happens_when_hands_return() -> None:
    session = new_session()
    run(session, 0.0, 2.0, ONE_HAND)

    run(session, 2.05, 2.1, TWO_HANDS)

    assert len(session.stack.items) == 1


def test_full_stack_stops_timer() -> None:
    session = new_session()

    run(session, 0.0, 31.0, TWO_HANDS)

    assert len(session.stack.items) == 8
    state = session.hud_state(31.0)
    assert state.done is True
    assert state.next_in is None


def test_reset_clears_stack_and_restarts_timer() -> None:
    session = new_session()
    run(session, 0.0, 2.0, TWO_HANDS)

    session.reset(2.0)

    assert session.stack.items == []
    assert session.hud_state(2.0).next_in == 1.5


def test_toggle_mode_switches_between_timer_and_pinch() -> None:
    session = new_session()

    session.toggle_mode(1.0)
    assert session.mode is TriggerMode.PINCH
    session.toggle_mode(2.0)
    assert session.mode is TriggerMode.TIMER


def test_toggle_mode_is_ignored_while_recording() -> None:
    session = new_session()
    session.recording = True

    session.toggle_mode(1.0)

    assert session.mode is TriggerMode.TIMER


def test_pinch_mode_stamps_on_pinch() -> None:
    session = new_session("pinch")
    pinching = [make_hand((300, 200), 100, pinch_ratio=0.2), make_hand((900, 500), 100)]
    run(session, 0.0, 3.0, TWO_HANDS)
    assert session.stack.items == []

    run(session, 3.05, 3.3, pinching)

    assert len(session.stack.items) == 1


def test_manual_stamp_without_box_uses_center_rect() -> None:
    session = new_session()

    session.manual_stamp(0.5, W, H)

    assert session.stack.items[0].rect == Rect(256, 144, 768, 432)


def test_pinch_is_kept_until_box_becomes_valid() -> None:
    session = new_session("pinch")
    run(session, 0.0, 3.0, TWO_HANDS)
    pinching_alone = [make_hand((300, 200), 100, pinch_ratio=0.2)]
    pinching_with_box = [make_hand((300, 200), 100, pinch_ratio=0.2), make_hand((900, 500), 100)]

    run(session, 3.05, 3.5, pinching_alone)
    assert session.stack.items == []
    run(session, 3.55, 3.7, pinching_with_box)

    assert len(session.stack.items) == 1


def test_long_pinch_stamps_once() -> None:
    session = new_session("pinch")
    pinching = [make_hand((300, 200), 100, pinch_ratio=0.2), make_hand((900, 500), 100)]
    run(session, 0.0, 3.0, TWO_HANDS)

    run(session, 3.05, 7.0, pinching)

    assert len(session.stack.items) == 1


def test_hud_marks_each_hand_and_pinch_state() -> None:
    session = new_session("pinch")
    hands = [make_hand((300, 200), 100, pinch_ratio=0.2), make_hand((900, 500), 100)]
    session.step(0.0, hands, W, H)

    markers = session.hud_state(0.0).markers

    assert sorted(markers) == [(300.0, 200.0, True), (900.0, 500.0, False)]
