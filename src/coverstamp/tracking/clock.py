class MonotonicMs:
    def __init__(self) -> None:
        self._last_ms: int | None = None

    def next(self, t: float) -> int:
        ms = int(t * 1000)
        if self._last_ms is not None and ms <= self._last_ms:
            ms = self._last_ms + 1
        self._last_ms = ms
        return ms
