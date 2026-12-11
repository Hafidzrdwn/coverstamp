PUNCH_DURATION_S = 0.16
PUNCH_START_SCALE = 1.08
FLASH_DURATION_S = 0.12
FLASH_START_ALPHA = 0.8


def transition_params(kind: str, age_s: float) -> tuple[float, float]:
    age = max(0.0, age_s)
    if kind == "hardcut":
        return 1.0, 0.0
    if kind == "punch":
        if age >= PUNCH_DURATION_S:
            return 1.0, 0.0
        eased = 1.0 - (1.0 - age / PUNCH_DURATION_S) ** 3
        return PUNCH_START_SCALE - (PUNCH_START_SCALE - 1.0) * eased, 0.0
    if kind == "flash":
        if age >= FLASH_DURATION_S:
            return 1.0, 0.0
        return 1.0, FLASH_START_ALPHA * (1.0 - age / FLASH_DURATION_S)
    raise ValueError(f"unknown transition kind: {kind}")
