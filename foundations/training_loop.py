import numpy as np
from numpy.typing import NDArray
from typing import Tuple


class Solution:
    def train(self, X: NDArray[np.float64], y: NDArray[np.float64], epochs: int, lr: float) -> Tuple[NDArray[np.float64], float]:
        r, c = X.shape
        w = np.zeros(c)
        b = 0
        
        
        

        for i in range(epochs):
            y_hat = X @ w + b
            dL_dw = 2 / r * X.T @ (y_hat - y)
            dL_db = 2 / r * np.sum(y_hat - y)

            w = w - lr * dL_dw
            b = b - lr * dL_db


        return (np.round(w, 5), round(b, 5))
