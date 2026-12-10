from coverstamp.fx.color import hex_to_bgr


def test_hex_to_bgr() -> None:
    assert hex_to_bgr("#39FF14") == (20, 255, 57)


def test_hex_to_bgr_accepts_lowercase_without_hash() -> None:
    assert hex_to_bgr("39ff14") == (20, 255, 57)
