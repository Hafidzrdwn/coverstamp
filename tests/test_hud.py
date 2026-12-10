import numpy as np

from coverstamp.hud import FpsMeter, HudState, draw_hud


def test_fps_meter_converges() -> None:
    meter = FpsMeter()
    fps = 0.0
    for i in range(200):
        fps = meter.tick(i / 30)

    assert abs(fps - 30) <= 0.5


def test_fps_meter_ignores_repeated_timestamp() -> None:
    meter = FpsMeter()
    meter.tick(0.0)
    fps = meter.tick(1 / 30)

    assert meter.tick(1 / 30) == fps


def test_draw_hud_does_not_change_shape() -> None:
    img = np.zeros((720, 1280, 3), np.uint8)
    state = HudState(
        recording=True,
        rec_elapsed=12.0,
        next_in=2.3,
        stamped=3,
        fps=24.0,
        timings={"hands": 4.2, "seg": 6.1, "face": 3.0, "render": 2.5},
    )

    draw_hud(img, state)

    assert img.shape == (720, 1280, 3)
    assert img.dtype == np.uint8


def test_draw_hud_draws_something() -> None:
    img = np.zeros((720, 1280, 3), np.uint8)
    img[:] = 128

    draw_hud(img, HudState())

    assert np.any(img != 128)


def test_draw_hud_draws_hand_markers() -> None:
    img = np.zeros((720, 1280, 3), np.uint8)

    draw_hud(img, HudState(show_help=False, markers=[(640.0, 360.0, True), (900.0, 500.0, False)]))

    assert np.any(img[350:371, 630:651] != 0)
    assert np.any(img[490:511, 890:911] != 0)
