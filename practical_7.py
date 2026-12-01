"""
Practical 7: Implementation of Making a Change Problem Using Dynamic Programming

Time and Space Complexities Summary:
--------------------------------------------------------------------------------
Variant                      | Time Complexity | Space Complexity
--------------------------------------------------------------------------------
Minimum Coins + Traceback    | O(n * A)        | O(A)
Number of Combinations       | O(n * A)        | O(A)
--------------------------------------------------------------------------------
Where n = number of coin denominations, A = target amount.
"""

import time


def _validate_inputs(coins: list[int], amount: int) -> None:
    if amount < 0:
        raise ValueError("amount must be non-negative.")
    if any(not isinstance(c, int) or isinstance(c, bool) or c <= 0 for c in coins):
        raise ValueError("All coin denominations must be positive integers.")


def make_change_dp(coins: list[int], amount: int) -> tuple[int, list[int]]:
    """
    Find the minimum number of coins required to make `amount` (unlimited supply).
    Returns (min_coins, coins_used), or (-1, []) if `amount` cannot be formed.
    Time: O(n * A) | Space: O(A)
    """
    _validate_inputs(coins, amount)
    if amount == 0:
        return 0, []

    inf = amount + 1
    dp = [inf] * (amount + 1)
    choice = [-1] * (amount + 1)
    dp[0] = 0

    for coin in coins:
        for curr in range(coin, amount + 1):
            if dp[curr - coin] + 1 < dp[curr]:
                dp[curr] = dp[curr - coin] + 1
                choice[curr] = coin

    if dp[amount] == inf:
        return -1, []

    used: list[int] = []
    curr = amount
    while curr > 0:
        c = choice[curr]
        used.append(c)
        curr -= c
    used.sort()
    return dp[amount], used


def count_change_ways_dp(coins: list[int], amount: int) -> int:
    """
    Count the number of distinct combinations of coins that sum to `amount`.
    Time: O(n * A) | Space: O(A)
    """
    _validate_inputs(coins, amount)
    dp = [0] * (amount + 1)
    dp[0] = 1

    for coin in coins:
        for curr in range(coin, amount + 1):
            dp[curr] += dp[curr - coin]

    return dp[amount]


def verify_make_change() -> None:
    """Verify minimum coins and combination counts on standard and edge cases."""
    cases = [
        ([1, 2, 5], 0, 0, [], 1),
        ([1, 3, 4], 6, 2, [3, 3], 4),      # Greedy picks 4+1+1 (3 coins); DP finds 3+3 (2 coins)
        ([1, 2, 5], 11, 3, [1, 5, 5], 11),
        ([2], 3, -1, [], 0),               # Impossible amount
        ([2, 5, 10], 1, -1, [], 0),
        ([1, 4, 6], 8, 2, [4, 4], 4),
    ]

    for coins, amount, exp_min, exp_used, exp_ways in cases:
        min_coins, used = make_change_dp(coins, amount)
        ways = count_change_ways_dp(coins, amount)

        assert min_coins == exp_min, f"Min coins mismatch for ({coins}, {amount}): got {min_coins}, expected {exp_min}"
        assert used == exp_used, f"Coins used mismatch: got {used}, expected {exp_used}"
        assert ways == exp_ways, f"Ways mismatch for ({coins}, {amount}): got {ways}, expected {exp_ways}"
        if min_coins != -1:
            assert sum(used) == amount and len(used) == min_coins

    print("Making a Change DP passed correctness verification.\n")


def print_complexity_table() -> None:
    """Print the theoretical time and space complexity table."""
    print("=== Theoretical Time & Space Complexities ===")
    header = f"{'Variant':<28} | {'Time Complexity':<16} | {'Space Complexity':<16}"
    print(header)
    print("-" * len(header))
    print(f"{'Minimum Coins + Traceback':<28} | {'O(n * A)':<16} | {'O(A)':<16}")
    print(f"{'Number of Combinations':<28} | {'O(n * A)':<16} | {'O(A)':<16}")
    print()


def run_sample_problem() -> None:
    """Demonstrate why DP outperforms greedy on non-canonical coin systems."""
    coins = [1, 3, 4]
    amount = 6
    min_coins, used = make_change_dp(coins, amount)
    ways = count_change_ways_dp(coins, amount)

    print("=== Sample Making a Change Problem ===")
    print(f"Denominations : {coins}")
    print(f"Target Amount : {amount}")
    print(f"Minimum Coins : {min_coins} -> {used}")
    print(f"Total Ways    : {ways}\n")


def run_time_analysis() -> None:
    """Benchmark Making a Change DP across increasing target amounts."""
    coins = [1, 2, 5, 10, 20, 50, 100]
    amounts = [500, 2000, 5000, 10000]

    print("=== Empirical Time Analysis ===")
    header = f"{'Amount (A)':<12} | {'Min Coins DP':<15} | {'Count Ways DP':<15}"
    print(header)
    print("-" * len(header))

    for amount in amounts:
        t0 = time.perf_counter()
        make_change_dp(coins, amount)
        t1 = time.perf_counter()
        count_change_ways_dp(coins, amount)
        t2 = time.perf_counter()

        print(f"{amount:<12} | {(t1 - t0) * 1000:>12.3f} ms | {(t2 - t1) * 1000:>12.3f} ms")
    print()


if __name__ == "__main__":
    verify_make_change()
    print_complexity_table()
    run_sample_problem()
    run_time_analysis()
