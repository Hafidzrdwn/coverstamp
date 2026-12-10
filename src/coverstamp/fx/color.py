def hex_to_bgr(color_hex: str) -> tuple[int, int, int]:
    digits = color_hex.removeprefix("#")
    red, green, blue = (int(digits[i : i + 2], 16) for i in (0, 2, 4))
    return blue, green, red
