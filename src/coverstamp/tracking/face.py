from dataclasses import dataclass

import numpy as np


@dataclass
class FaceLandmarks:
    points: np.ndarray
