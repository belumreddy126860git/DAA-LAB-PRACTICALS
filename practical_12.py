"""
Practical 12: Implementation of Travelling Salesman Problem (TSP)

Approaches Implemented:
1. Held-Karp Dynamic Programming (Bitmask DP) - Optimal & exponentially faster than brute force
2. Brute-Force (Permutations) - Baseline reference for small instances

Time and Space Complexities Summary:
--------------------------------------------------------------------------------
Approach                    | Time Complexity | Space Complexity
--------------------------------------------------------------------------------
Held-Karp (Bitmask DP)      | O(n^2 * 2^n)    | O(n * 2^n)
Brute-Force (Permutations)  | O(n!)           | O(n)
--------------------------------------------------------------------------------
Where n is the number of cities.
"""

from itertools import permutations
import random
import time

INF = float("inf")


def _validate_matrix(matrix: list[list[float]], start: int) -> int:
    n = len(matrix)
    if n == 0:
        raise ValueError("Cost matrix must not be empty.")
    for row in matrix:
        if len(row) != n:
            raise ValueError("Cost matrix must be square (n x n).")
    if not (0 <= start < n):
        raise ValueError(f"start city must be in range [0, {n - 1}].")
    return n


def tsp_held_karp(cost_matrix: list[list[float]], start: int = 0) -> tuple[float, list[int]]:
    """
    Solve the Travelling Salesman Problem exactly using Held-Karp Bitmask DP.
    Returns (min_tour_cost, tour_list_starting_and_ending_at_start),
    or (INF, []) if no valid tour exists.
    Time: O(n^2 * 2^n) | Space: O(n * 2^n)
    """
    n = _validate_matrix(cost_matrix, start)
    if n == 1:
        return 0, [start, start]

    full_mask = (1 << n) - 1
    start_mask = 1 << start

    dp: list[list[float]] = [[INF] * n for _ in range(1 << n)]
    parent: list[list[int]] = [[-1] * n for _ in range(1 << n)]
    dp[start_mask][start] = 0

    for mask in range(1 << n):
        if not (mask & start_mask):
            continue
        for last in range(n):
            curr_cost = dp[mask][last]
            if curr_cost == INF:
                continue
            for nxt in range(n):
                if mask & (1 << nxt):
                    continue
                edge_cost = cost_matrix[last][nxt]
                if edge_cost == INF:
                    continue
                next_mask = mask | (1 << nxt)
                candidate = curr_cost + edge_cost
                if candidate < dp[next_mask][nxt]:
                    dp[next_mask][nxt] = candidate
                    parent[next_mask][nxt] = last

    best_cost = INF
    best_last = -1
    for last in range(n):
        if last == start or dp[full_mask][last] == INF or cost_matrix[last][start] == INF:
            continue
        total = dp[full_mask][last] + cost_matrix[last][start]
        if total < best_cost:
            best_cost = total
            best_last = last

    if best_cost == INF:
        return INF, []

    tour = [start]
    mask = full_mask
    curr = best_last
    rev_path: list[int] = []
    while curr != start:
        rev_path.append(curr)
        prev = parent[mask][curr]
        mask ^= 1 << curr
        curr = prev

    tour.extend(reversed(rev_path))
    tour.append(start)
    return best_cost, tour


def tsp_bruteforce(cost_matrix: list[list[float]], start: int = 0) -> tuple[float, list[int]]:
    """
    Solve TSP by checking all (n - 1)! permutations of the remaining cities.
    Time: O(n!) | Space: O(n)
    """
    n = _validate_matrix(cost_matrix, start)
    if n == 1:
        return 0, [start, start]

    others = [i for i in range(n) if i != start]
    best_cost = INF
    best_tour: list[int] = []

    for perm in permutations(others):
        total = 0.0
        curr = start
        valid = True
        for nxt in perm:
            if cost_matrix[curr][nxt] == INF:
                valid = False
                break
            total += cost_matrix[curr][nxt]
            curr = nxt
        if valid and cost_matrix[curr][start] != INF:
            total += cost_matrix[curr][start]
            if total < best_cost:
                best_cost = total
                best_tour = [start, *perm, start]

    return (best_cost, best_tour) if best_cost != INF else (INF, [])


def verify_tsp() -> None:
    """Verify Held-Karp DP against brute force on symmetric, asymmetric, and edge cases."""
    # Single city
    assert tsp_held_karp([[0]], start=0) == (0, [0, 0])

    # Classic 4-city symmetric example (optimal cost = 80: 0 -> 1 -> 3 -> 2 -> 0)
    sym_4 = [
        [0, 10, 15, 20],
        [10, 0, 35, 25],
        [15, 35, 0, 30],
        [20, 25, 30, 0],
    ]
    dp_cost, dp_tour = tsp_held_karp(sym_4, start=0)
    bf_cost, _ = tsp_bruteforce(sym_4, start=0)
    assert dp_cost == 80 and bf_cost == 80
    assert dp_tour[0] == 0 and dp_tour[-1] == 0 and len(set(dp_tour[:-1])) == 4

    # Random asymmetric 6-city instances
    random.seed(7)
    for _ in range(5):
        n = 6
        mat = [[0 if i == j else random.randint(1, 50) for j in range(n)] for i in range(n)]
        c1, t1 = tsp_held_karp(mat, start=0)
        c2, _ = tsp_bruteforce(mat, start=0)
        assert c1 == c2, f"Mismatch: Held-Karp {c1} vs Brute-Force {c2}"
        assert len(t1) == n + 1

    # Unreachable tour
    disconnected = [
        [0, 5, INF],
        [5, 0, INF],
        [INF, INF, 0],
    ]
    assert tsp_held_karp(disconnected) == (INF, [])

    print("TSP (Held-Karp DP and Brute-Force) passed correctness verification.\n")


def print_complexity_table() -> None:
    """Print the theoretical time and space complexity table."""
    print("=== Theoretical Time & Space Complexities ===")
    header = f"{'Approach':<28} | {'Time Complexity':<16} | {'Space Complexity':<16}"
    print(header)
    print("-" * len(header))
    print(f"{'Held-Karp (Bitmask DP)':<28} | {'O(n^2 * 2^n)':<16} | {'O(n * 2^n)':<16}")
    print(f"{'Brute-Force (Permutations)':<28} | {'O(n!)':<16} | {'O(n)':<16}")
    print()


def run_sample_demo() -> None:
    """Display optimal TSP tour for a 4-city cost matrix."""
    cost_matrix = [
        [0, 10, 15, 20],
        [10, 0, 35, 25],
        [15, 35, 0, 30],
        [20, 25, 30, 0],
    ]
    min_cost, tour = tsp_held_karp(cost_matrix, start=0)

    print("=== Sample Travelling Salesman Problem (4 Cities) ===")
    for row in cost_matrix:
        print("  " + " ".join(f"{val:>4}" for val in row))
    print(f"Minimum Tour Cost : {min_cost}")
    print(f"Optimal Tour      : {' -> '.join(str(city) for city in tour)}\n")


def run_time_analysis() -> None:
    """Compare execution times of Held-Karp DP vs Brute-Force across city counts."""
    random.seed(42)
    sizes = [5, 7, 8, 9]

    print("=== Empirical Time Analysis (Held-Karp DP vs Brute-Force) ===")
    header = f"{'Cities (n)':<12} | {'Held-Karp DP':<15} | {'Brute-Force':<15}"
    print(header)
    print("-" * len(header))

    for n in sizes:
        mat = [[0 if i == j else random.randint(1, 100) for j in range(n)] for i in range(n)]

        t0 = time.perf_counter()
        tsp_held_karp(mat, start=0)
        t1 = time.perf_counter()
        tsp_bruteforce(mat, start=0)
        t2 = time.perf_counter()

        print(f"{n:<12} | {(t1 - t0) * 1000:>12.3f} ms | {(t2 - t1) * 1000:>12.3f} ms")
    print()


if __name__ == "__main__":
    verify_tsp()
    print_complexity_table()
    run_sample_demo()
    run_time_analysis()
