import numpy as np


class GhostTrail:
    def __init__(self, decay: float = 0.90) -> None:
        self.decay = decay
        self._ghost: np.ndarray | None = None

    def update(self, mask: np.ndarray) -> np.ndarray:
        if self._ghost is None or self._ghost.shape != mask.shape:
            self._ghost = mask.astype(np.float32, copy=True)
        else:
            self._ghost = np.maximum(self._ghost * self.decay, mask)
        return self._ghost

    def reset(self) -> None:
        self._ghost = None
