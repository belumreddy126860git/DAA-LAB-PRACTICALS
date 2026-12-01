"""
Practical 2: Implementation and Time Analysis of Searching Algorithms
Algorithms: Linear Search and Binary Search (Iterative & Recursive)

Time and Space Complexities Summary:
--------------------------------------------------------------------------------
Algorithm                 | Best Case | Average Case | Worst Case | Space Complexity
--------------------------------------------------------------------------------
Linear Search             | O(1)      | O(n)         | O(n)       | O(1)
Binary Search (Iterative) | O(1)      | O(log n)     | O(log n)   | O(1)
Binary Search (Recursive) | O(1)      | O(log n)     | O(log n)   | O(log n) (Stack)
--------------------------------------------------------------------------------
Note: Binary Search requires the input list to be sorted.
"""

import time
from typing import Callable


def linear_search(arr: list[int], target: int) -> int:
    """
    Search for target in arr sequentially from left to right.
    Returns the index of the first occurrence if found, else -1.
    Time: Best O(1), Average O(n), Worst O(n) | Space: O(1)
    """
    for i, value in enumerate(arr):
        if value == target:
            return i
    return -1


def binary_search_iterative(arr: list[int], target: int) -> int:
    """
    Search for target in a sorted list using iterative Binary Search.
    Returns an index where target occurs if found, else -1.
    Time: Best O(1), Average O(log n), Worst O(log n) | Space: O(1)
    """
    low = 0
    high = len(arr) - 1

    while low <= high:
        mid = low + (high - low) // 2
        if arr[mid] == target:
            return mid
        if arr[mid] < target:
            low = mid + 1
        else:
            high = mid - 1
    return -1


def binary_search_recursive(arr: list[int], target: int, low: int = 0, high: int | None = None) -> int:
    """
    Search for target in a sorted list using recursive Binary Search.
    Returns an index where target occurs if found, else -1.
    Time: Best O(1), Average O(log n), Worst O(log n) | Space: O(log n)
    """
    if high is None:
        high = len(arr) - 1

    if low > high:
        return -1

    mid = low + (high - low) // 2
    if arr[mid] == target:
        return mid
    if arr[mid] < target:
        return binary_search_recursive(arr, target, mid + 1, high)
    return binary_search_recursive(arr, target, low, mid - 1)


ALGORITHMS: dict[str, Callable[[list[int], int], int]] = {
    "Linear Search": linear_search,
    "Binary Search (Iter)": binary_search_iterative,
    "Binary Search (Rec)": binary_search_recursive,
}


def verify_algorithms() -> None:
    """Verify correctness of all search functions on edge and typical cases."""
    sorted_cases = [
        ([], 5),
        ([10], 10),
        ([10], 5),
        ([1, 3, 5, 7, 9, 11], 1),
        ([1, 3, 5, 7, 9, 11], 7),
        ([1, 3, 5, 7, 9, 11], 11),
        ([1, 3, 5, 7, 9, 11], 4),
    ]

    for name, func in ALGORITHMS.items():
        for arr, target in sorted_cases:
            idx = func(arr, target)
            if target in arr:
                assert 0 <= idx < len(arr) and arr[idx] == target, (
                    f"{name} failed on {arr}, target={target}: got {idx}"
                )
            else:
                assert idx == -1, f"{name} failed on missing target {target}: got {idx}"

    # Linear search also works on unsorted lists
    unsorted = [42, 7, 19, 3, 25]
    assert linear_search(unsorted, 19) == 2
    assert linear_search(unsorted, 99) == -1
    print("All searching algorithms passed correctness verification.\n")


def print_complexity_table() -> None:
    """Print the theoretical time and space complexity table."""
    print("=== Theoretical Time & Space Complexities ===")
    rows = [
        ("Linear Search", "O(1)", "O(n)", "O(n)", "O(1)"),
        ("Binary Search (Iter)", "O(1)", "O(log n)", "O(log n)", "O(1)"),
        ("Binary Search (Rec)", "O(1)", "O(log n)", "O(log n)", "O(log n) stack"),
    ]
    header = f"{'Algorithm':<21} | {'Best':<6} | {'Average':<8} | {'Worst':<8} | {'Space':<15}"
    print(header)
    print("-" * len(header))
    for alg, best, avg, worst, space in rows:
        print(f"{alg:<21} | {best:<6} | {avg:<8} | {worst:<8} | {space:<15}")
    print()


def measure_time_us(func: Callable[[list[int], int], int], arr: list[int], target: int, repeats: int = 200) -> float:
    """Return average execution time per search in microseconds."""
    start = time.perf_counter()
    for _ in range(repeats):
        func(arr, target)
    end = time.perf_counter()
    return ((end - start) / repeats) * 1_000_000.0


def run_time_analysis() -> None:
    """Compare execution time of Linear Search vs Binary Search on sorted arrays."""
    sizes = [10_000, 50_000, 100_000, 500_000]
    cases = {
        "Best Case (First Element for Linear / Middle for Binary)": None,
        "Worst Case (Target Not Found)": -1,
    }

    for case_label, fixed_target in cases.items():
        print(f"=== {case_label} ===")
        header = f"{'Size (n)':<10} | " + " | ".join(f"{name:<21}" for name in ALGORITHMS)
        print(header)
        print("-" * len(header))

        for n in sizes:
            arr = list(range(n))
            timings = []
            for name, func in ALGORITHMS.items():
                if fixed_target is None:
                    target = arr[0] if name == "Linear Search" else arr[(n - 1) // 2]
                else:
                    target = fixed_target
                elapsed_us = measure_time_us(func, arr, target)
                timings.append(f"{elapsed_us:>18.3f} us")
            print(f"{n:<10} | " + " | ".join(timings))
        print()


if __name__ == "__main__":
    verify_algorithms()
    print_complexity_table()
    run_time_analysis()
