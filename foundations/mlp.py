import numpy as np
from numpy.typing import NDArray
from typing import List


class Solution:
    def forward(self, x: NDArray[np.float64], weights: List[NDArray[np.float64]], biases: List[NDArray[np.float64]]) -> NDArray[np.float64]:
        z = weights[0] @ x + biases[0]
        h = np.maximum(0, z)

        for i in range(1, len(weights)):
            z = weights[i] @ h + biases[i]
            h = np.maximum(0, z)

        return np.round(h, 5)
