class Solution:
    def get_minimizer(self, iterations: int, learning_rate: float, init: int) -> float:
        def f_prime(x):
            return 2 * x
    
        x = init

        for i in range(iterations):
            x = x - learning_rate * f_prime(x)

        return round(x, 5)
