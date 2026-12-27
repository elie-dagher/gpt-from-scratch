import numpy as np
from numpy.typing import NDArray
from foundations.activations import Solution as Activations

class Solution:
    def forward(self, x: NDArray[np.float64], w: NDArray[np.float64], b: float, activation: str) -> float:
        z = np.dot(x, w) + b
        act = Activations()

        if activation == "sigmoid":
            res = act.sigmoid(z)
        else:
            res = act.relu(z)

        return np.round(res, 5)
