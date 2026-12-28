import numpy as np
from typing import List


class Solution:
    def forward_and_backward(self, x: List[float], W1: List[List[float]], b1: List[float], W2: List[List[float]], b2: List[float], y_true: List[float]) -> dict:
        x, W1, b1, W2, b2, y_true = (np.array(v, dtype=float) for v in (x, W1, b1, W2, b2, y_true))

        # Forward
        z1 = W1 @ x + b1
        a1 = np.maximum(0, z1)
        y_pred = W2 @ a1 + b2
        loss = np.mean((y_pred - y_true) ** 2)

        # Backward: layer 2
        dz2 = 2 * (y_pred - y_true) / len(y_true)
        dW2 = np.outer(dz2, a1)
        db2 = dz2

        # Backward: layer 1
        dz1 = (W2.T @ dz2) * (z1 > 0)
        dW1 = np.outer(dz1, x)
        db1 = dz1

        return {
            'loss': round(float(loss), 4),
            'dW1': np.round(dW1, 4).tolist(),
            'db1': np.round(db1, 4).tolist(),
            'dW2': np.round(dW2, 4).tolist(),
            'db2': np.round(db2, 4).tolist(),
        }