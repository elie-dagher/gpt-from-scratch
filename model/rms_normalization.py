import numpy as np
from typing import List


class Solution:
    def rms_norm(self, x: List[float], gamma: List[float], eps: float) -> List[float]:
        x, gamma = np.array(x), np.array(gamma)

        rms = np.sqrt(np.mean(x ** 2) + eps)
        out = gamma * x / rms

        return np.round(out, 4).tolist()
