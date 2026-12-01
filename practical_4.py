"""
Practical 4: Factorial Program Using Iterative and Recursive Methods

Time and Space Complexities Summary:
--------------------------------------------------------------------------------
Method              | Time Complexity | Space Complexity
--------------------------------------------------------------------------------
Iterative Factorial | O(n)            | O(1) (Constant auxiliary space)
Recursive Factorial | O(n)            | O(n) (Recursion call stack)
--------------------------------------------------------------------------------
Note: Because Python supports arbitrary-precision integers, arithmetic on very
large factorials also scales with the digit length of the result.
"""

import math
import time
from typing import Callable


def _validate_non_negative(n: int) -> None:
    if not isinstance(n, int) or isinstance(n, bool):
        raise TypeError("Input must be an integer.")
    if n < 0:
        raise ValueError("Factorial is not defined for negative numbers.")


def factorial_iterative(n: int) -> int:
    """
    Compute n! iteratively using a loop.
    Time: O(n) | Space: O(1) auxiliary
    """
    _validate_non_negative(n)
    result = 1
    for i in range(2, n + 1):
        result *= i
    return result


def factorial_recursive(n: int) -> int:
    """
    Compute n! recursively.
    Time: O(n) | Space: O(n) (call stack)
    """
    _validate_non_negative(n)
    return _factorial_rec_helper(n)


def _factorial_rec_helper(n: int) -> int:
    if n <= 1:
        return 1
    return n * _factorial_rec_helper(n - 1)


METHODS: dict[str, Callable[[int], int]] = {
    "Iterative": factorial_iterative,
    "Recursive": factorial_recursive,
}


def verify_factorials() -> None:
    """Verify iterative and recursive implementations against math.factorial."""
    for n in [0, 1, 2, 5, 10, 20, 100]:
        expected = math.factorial(n)
        for name, func in METHODS.items():
            got = func(n)
            assert got == expected, f"{name} failed for n={n}: got {got}, expected {expected}"

    for name, func in METHODS.items():
        try:
            func(-1)
            raise AssertionError(f"{name} should raise ValueError for negative input")
        except ValueError:
            pass

    print("Iterative and recursive factorial functions passed correctness verification.\n")


def print_complexity_table() -> None:
    """Print the theoretical time and space complexity table."""
    print("=== Theoretical Time & Space Complexities ===")
    header = f"{'Method':<20} | {'Time Complexity':<16} | {'Space Complexity':<25}"
    print(header)
    print("-" * len(header))
    print(f"{'Iterative':<20} | {'O(n)':<16} | {'O(1)':<25}")
    print(f"{'Recursive':<20} | {'O(n)':<16} | {'O(n) (call stack)':<25}")
    print()


def measure_time_us(func: Callable[[int], int], n: int, repeats: int = 500) -> float:
    """Return average execution time per call in microseconds."""
    start = time.perf_counter()
    for _ in range(repeats):
        func(n)
    end = time.perf_counter()
    return ((end - start) / repeats) * 1_000_000.0


def run_time_analysis() -> None:
    """Compare execution times of iterative vs recursive factorial."""
    test_values = [10, 50, 100, 300, 500]
    print("=== Empirical Time Analysis (Microseconds per Call) ===")
    header = f"{'n':<8} | {'Iterative':<15} | {'Recursive':<15}"
    print(header)
    print("-" * len(header))

    for n in test_values:
        t_iter = measure_time_us(factorial_iterative, n)
        t_rec = measure_time_us(factorial_recursive, n)
        print(f"{n:<8} | {t_iter:>12.3f} us | {t_rec:>12.3f} us")
    print()


def print_sample_outputs() -> None:
    """Display sample factorial values."""
    print("=== Sample Outputs ===")
    for n in [0, 1, 5, 7]:
        print(f"{n}! -> Iterative: {factorial_iterative(n)}, Recursive: {factorial_recursive(n)}")


if __name__ == "__main__":
    verify_factorials()
    print_complexity_table()
    run_time_analysis()
    print_sample_outputs()
