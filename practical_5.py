"""
Practical 5: Implementation of 0/1 Knapsack Problem Using Dynamic Programming

Time and Space Complexities Summary:
--------------------------------------------------------------------------------
Approach                  | Time Complexity | Space Complexity
--------------------------------------------------------------------------------
DP Table (2D + Traceback) | O(n * W)        | O(n * W)
DP Space-Optimized (1D)   | O(n * W)        | O(W)
--------------------------------------------------------------------------------
Where n = number of items, W = knapsack capacity (pseudo-polynomial time).
"""

import random
import time


def _validate_inputs(weights: list[int], values: list[int], capacity: int) -> None:
    if len(weights) != len(values):
        raise ValueError("weights and values must have the same length.")
    if capacity < 0:
        raise ValueError("capacity must be non-negative.")
    if any(w < 0 for w in weights):
        raise ValueError("All item weights must be non-negative.")


def knapsack_dp(weights: list[int], values: list[int], capacity: int) -> tuple[int, list[int]]:
    """
    Solve the 0/1 Knapsack problem using a 2D Dynamic Programming table.
    Returns (max_value, selected_item_indices) in ascending index order.
    Time: O(n * W) | Space: O(n * W)
    """
    _validate_inputs(weights, values, capacity)
    n = len(weights)
    dp = [[0] * (capacity + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        w_i = weights[i - 1]
        v_i = values[i - 1]
        for cap in range(capacity + 1):
            if w_i <= cap:
                dp[i][cap] = max(dp[i - 1][cap], v_i + dp[i - 1][cap - w_i])
            else:
                dp[i][cap] = dp[i - 1][cap]

    # Reconstruct chosen item indices
    selected: list[int] = []
    cap = capacity
    for i in range(n, 0, -1):
        if dp[i][cap] != dp[i - 1][cap]:
            item_idx = i - 1
            selected.append(item_idx)
            cap -= weights[item_idx]

    selected.reverse()
    return dp[n][capacity], selected


def knapsack_dp_space_optimized(weights: list[int], values: list[int], capacity: int) -> int:
    """
    Solve the 0/1 Knapsack problem using a 1D Dynamic Programming array.
    Iterates capacity backwards to avoid reusing an item more than once.
    Time: O(n * W) | Space: O(W)
    """
    _validate_inputs(weights, values, capacity)
    dp = [0] * (capacity + 1)

    for w_i, v_i in zip(weights, values):
        for cap in range(capacity, w_i - 1, -1):
            candidate = v_i + dp[cap - w_i]
            if candidate > dp[cap]:
                dp[cap] = candidate

    return dp[capacity]


def _knapsack_bruteforce(weights: list[int], values: list[int], capacity: int) -> int:
    """Exhaustive reference solver for small verification test cases."""
    n = len(weights)
    best = 0
    for mask in range(1 << n):
        total_w = 0
        total_v = 0
        for i in range(n):
            if mask & (1 << i):
                total_w += weights[i]
                total_v += values[i]
        if total_w <= capacity and total_v > best:
            best = total_v
    return best


def verify_knapsack() -> None:
    """Verify 2D DP and 1D DP implementations against brute-force reference."""
    test_cases = [
        ([], [], 10),
        ([5], [10], 4),
        ([5], [10], 5),
        ([1, 3, 4, 5], [1, 4, 5, 7], 7),
        ([10, 20, 30], [60, 100, 120], 50),
        ([2, 3, 4, 5], [3, 4, 5, 6], 0),
        ([0, 2, 3], [5, 10, 20], 3),
    ]

    for weights, values, capacity in test_cases:
        expected = _knapsack_bruteforce(weights, values, capacity)
        max_val_2d, selected = knapsack_dp(weights, values, capacity)
        max_val_1d = knapsack_dp_space_optimized(weights, values, capacity)

        assert max_val_2d == expected, f"2D DP mismatch: got {max_val_2d}, expected {expected}"
        assert max_val_1d == expected, f"1D DP mismatch: got {max_val_1d}, expected {expected}"
        assert sum(weights[i] for i in selected) <= capacity, "Selected items exceed capacity"
        assert sum(values[i] for i in selected) == max_val_2d, "Selected items value mismatch"

    print("0/1 Knapsack DP implementations passed correctness verification.\n")


def print_complexity_table() -> None:
    """Print the theoretical time and space complexity table."""
    print("=== Theoretical Time & Space Complexities ===")
    header = f"{'Approach':<26} | {'Time Complexity':<16} | {'Space Complexity':<18}"
    print(header)
    print("-" * len(header))
    print(f"{'2D DP Table + Traceback':<26} | {'O(n * W)':<16} | {'O(n * W)':<18}")
    print(f"{'1D Space-Optimized DP':<26} | {'O(n * W)':<16} | {'O(W)':<18}")
    print()


def run_sample_problem() -> None:
    """Demonstrate solving a sample 0/1 Knapsack instance with item traceback."""
    weights = [10, 20, 30]
    values = [60, 100, 120]
    capacity = 50

    max_value, selected = knapsack_dp(weights, values, capacity)
    print("=== Sample 0/1 Knapsack Problem ===")
    print(f"Weights : {weights}")
    print(f"Values  : {values}")
    print(f"Capacity: {capacity}")
    print(f"Maximum Value       : {max_value}")
    print(f"Selected Item Index : {selected}")
    print(f"Selected Weights    : {[weights[i] for i in selected]} (Total = {sum(weights[i] for i in selected)})")
    print(f"Selected Values     : {[values[i] for i in selected]}\n")


def run_time_analysis() -> None:
    """Benchmark 2D DP vs 1D Space-Optimized DP across increasing (n, W)."""
    random.seed(42)
    configs = [(20, 100), (50, 200), (100, 500), (200, 1000)]

    print("=== Empirical Time Analysis ===")
    header = f"{'(Items n, Capacity W)':<23} | {'2D DP (ms)':<14} | {'1D DP (ms)':<14}"
    print(header)
    print("-" * len(header))

    for n, cap in configs:
        weights = [random.randint(1, max(2, cap // 4)) for _ in range(n)]
        values = [random.randint(10, 200) for _ in range(n)]

        t0 = time.perf_counter()
        knapsack_dp(weights, values, cap)
        t1 = time.perf_counter()
        knapsack_dp_space_optimized(weights, values, cap)
        t2 = time.perf_counter()

        print(f"{f'({n}, {cap})':<23} | {(t1 - t0) * 1000:>11.3f} ms | {(t2 - t1) * 1000:>11.3f} ms")
    print()


if __name__ == "__main__":
    verify_knapsack()
    print_complexity_table()
    run_sample_problem()
    run_time_analysis()
