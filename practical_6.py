"""
Practical 6: Implementation of Matrix Chain Multiplication Using Dynamic Programming

Time and Space Complexities Summary:
--------------------------------------------------------------------------------
Algorithm                   | Time Complexity | Space Complexity
--------------------------------------------------------------------------------
Matrix Chain Multiplication | O(n^3)          | O(n^2)
--------------------------------------------------------------------------------
Where n is the number of matrices (dims array has length n + 1).
"""

import random
import time


def _validate_dims(dims: list[int]) -> None:
    if len(dims) < 2:
        raise ValueError("dims must contain at least 2 values (representing at least 1 matrix).")
    if any(not isinstance(d, int) or isinstance(d, bool) or d <= 0 for d in dims):
        raise ValueError("All matrix dimensions must be positive integers.")


def matrix_chain_order(dims: list[int]) -> tuple[int, str]:
    """
    Compute the minimum number of scalar multiplications needed to multiply
    a chain of n matrices, where matrix A_i (1-indexed) has shape dims[i-1] x dims[i].
    Returns (min_cost, optimal_parenthesization).
    Time: O(n^3) | Space: O(n^2)
    """
    _validate_dims(dims)
    n = len(dims) - 1

    if n == 1:
        return 0, "A1"

    m = [[0] * n for _ in range(n)]
    split = [[0] * n for _ in range(n)]

    # chain_len is the subchain length from 2 to n
    for chain_len in range(2, n + 1):
        for i in range(n - chain_len + 1):
            j = i + chain_len - 1
            best_cost = float("inf")
            best_k = i
            for k in range(i, j):
                cost = m[i][k] + m[k + 1][j] + dims[i] * dims[k + 1] * dims[j + 1]
                if cost < best_cost:
                    best_cost = cost
                    best_k = k
            m[i][j] = int(best_cost)
            split[i][j] = best_k

    parenthesization = _build_parenthesization(split, 0, n - 1)
    return m[0][n - 1], parenthesization


def _build_parenthesization(split: list[list[int]], i: int, j: int) -> str:
    """Reconstruct optimal parenthesization string from the split table."""
    if i == j:
        return f"A{i + 1}"
    k = split[i][j]
    left = _build_parenthesization(split, i, k)
    right = _build_parenthesization(split, k + 1, j)
    return f"({left} * {right})"


def _mcm_recursive_ref(dims: list[int], i: int, j: int) -> int:
    """Exhaustive recursive reference for small verification test cases."""
    if i == j:
        return 0
    return min(
        _mcm_recursive_ref(dims, i, k)
        + _mcm_recursive_ref(dims, k + 1, j)
        + dims[i] * dims[k + 1] * dims[j + 1]
        for k in range(i, j)
    )


def verify_mcm() -> None:
    """Verify DP implementation against known textbook cases and recursive reference."""
    known_cases = [
        ([10, 20], 0, "A1"),
        ([10, 30, 5, 60], 4500, "((A1 * A2) * A3)"),
        ([40, 20, 30, 10, 30], 26000, "((A1 * (A2 * A3)) * A4)"),
        ([30, 35, 15, 5, 10, 20, 25], 15125, "((A1 * (A2 * A3)) * ((A4 * A5) * A6))"),
    ]

    for dims, expected_cost, expected_paren in known_cases:
        cost, paren = matrix_chain_order(dims)
        assert cost == expected_cost, f"Cost mismatch for {dims}: got {cost}, expected {expected_cost}"
        assert paren == expected_paren, f"Parenthesization mismatch: got {paren}, expected {expected_paren}"
        ref_cost = _mcm_recursive_ref(dims, 0, len(dims) - 2)
        assert cost == ref_cost

    print("Matrix Chain Multiplication DP passed correctness verification.\n")


def print_complexity_table() -> None:
    """Print the theoretical time and space complexity table."""
    print("=== Theoretical Time & Space Complexities ===")
    header = f"{'Algorithm':<28} | {'Time Complexity':<16} | {'Space Complexity':<16}"
    print(header)
    print("-" * len(header))
    print(f"{'Matrix Chain Multiplication':<28} | {'O(n^3)':<16} | {'O(n^2)':<16}")
    print()


def run_sample_problem() -> None:
    """Display step summary for the classic 6-matrix chain example."""
    dims = [30, 35, 15, 5, 10, 20, 25]
    min_cost, order = matrix_chain_order(dims)
    shapes = [f"A{i + 1}({dims[i]}x{dims[i + 1]})" for i in range(len(dims) - 1)]

    print("=== Sample Matrix Chain Multiplication ===")
    print(f"Dimensions : {dims}")
    print(f"Matrices   : {', '.join(shapes)}")
    print(f"Min Scalar Multiplications : {min_cost}")
    print(f"Optimal Parenthesization   : {order}\n")


def run_time_analysis() -> None:
    """Benchmark Matrix Chain Multiplication across increasing chain lengths."""
    random.seed(42)
    matrix_counts = [10, 25, 50, 100]

    print("=== Empirical Time Analysis ===")
    header = f"{'Matrices (n)':<14} | {'Execution Time':<16}"
    print(header)
    print("-" * len(header))

    for n in matrix_counts:
        dims = [random.randint(5, 100) for _ in range(n + 1)]
        start = time.perf_counter()
        matrix_chain_order(dims)
        end = time.perf_counter()
        print(f"{n:<14} | {(end - start) * 1000:>13.3f} ms")
    print()


if __name__ == "__main__":
    verify_mcm()
    print_complexity_table()
    run_sample_problem()
    run_time_analysis()
