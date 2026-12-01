"""
Practical 1: Implementation and Time Analysis of Sorting Algorithms
Algorithms: Bubble Sort, Selection Sort, Insertion Sort, Merge Sort, Quick Sort

Time and Space Complexities Summary:
--------------------------------------------------------------------------------
Algorithm       | Best Case    | Average Case | Worst Case   | Space Complexity
--------------------------------------------------------------------------------
Bubble Sort     | O(n)         | O(n^2)       | O(n^2)       | O(1) (In-place)
Selection Sort  | O(n^2)       | O(n^2)       | O(n^2)       | O(1) (In-place)
Insertion Sort  | O(n)         | O(n^2)       | O(n^2)       | O(1) (In-place)
Merge Sort      | O(n log n)   | O(n log n)   | O(n log n)   | O(n) (Auxiliary)
Quick Sort      | O(n log n)   | O(n log n)   | O(n^2)       | O(log n) avg / O(n) worst (Stack)
--------------------------------------------------------------------------------
"""

import random
import time
from typing import Callable


def bubble_sort(arr: list[int]) -> list[int]:
    """
    Sort a copy of the list using Bubble Sort (with early-exit optimization).
    Time: Best O(n), Average O(n^2), Worst O(n^2) | Space: O(1) auxiliary
    """
    a = arr.copy()
    n = len(a)
    for i in range(n - 1):
        swapped = False
        for j in range(n - 1 - i):
            if a[j] > a[j + 1]:
                a[j], a[j + 1] = a[j + 1], a[j]
                swapped = True
        if not swapped:
            break
    return a


def selection_sort(arr: list[int]) -> list[int]:
    """
    Sort a copy of the list using Selection Sort.
    Time: Best O(n^2), Average O(n^2), Worst O(n^2) | Space: O(1) auxiliary
    """
    a = arr.copy()
    n = len(a)
    for i in range(n - 1):
        min_idx = i
        for j in range(i + 1, n):
            if a[j] < a[min_idx]:
                min_idx = j
        if min_idx != i:
            a[i], a[min_idx] = a[min_idx], a[i]
    return a


def insertion_sort(arr: list[int]) -> list[int]:
    """
    Sort a copy of the list using Insertion Sort.
    Time: Best O(n), Average O(n^2), Worst O(n^2) | Space: O(1) auxiliary
    """
    a = arr.copy()
    for i in range(1, len(a)):
        key = a[i]
        j = i - 1
        while j >= 0 and a[j] > key:
            a[j + 1] = a[j]
            j -= 1
        a[j + 1] = key
    return a


def merge_sort(arr: list[int]) -> list[int]:
    """
    Sort a copy of the list using Merge Sort (Divide and Conquer).
    Time: Best O(n log n), Average O(n log n), Worst O(n log n) | Space: O(n)
    """
    if len(arr) <= 1:
        return arr.copy()

    mid = len(arr) // 2
    left = merge_sort(arr[:mid])
    right = merge_sort(arr[mid:])
    return _merge(left, right)


def _merge(left: list[int], right: list[int]) -> list[int]:
    merged: list[int] = []
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            j += 1
    merged.extend(left[i:])
    merged.extend(right[j:])
    return merged


def quick_sort(arr: list[int]) -> list[int]:
    """
    Sort a copy of the list using in-place Quick Sort with randomized pivot.
    Time: Best O(n log n), Average O(n log n), Worst O(n^2)
    Space: O(log n) average / O(n) worst (recursion stack)
    """
    a = arr.copy()
    _quick_sort_inplace(a, 0, len(a) - 1)
    return a


def _quick_sort_inplace(a: list[int], low: int, high: int) -> None:
    if low >= high:
        return
    pivot_idx = _partition(a, low, high)
    _quick_sort_inplace(a, low, pivot_idx - 1)
    _quick_sort_inplace(a, pivot_idx + 1, high)


def _partition(a: list[int], low: int, high: int) -> int:
    # Randomized pivot avoids worst-case O(n^2) behavior on already-sorted inputs.
    rand_idx = random.randint(low, high)
    a[rand_idx], a[high] = a[high], a[rand_idx]
    pivot = a[high]

    i = low - 1
    for j in range(low, high):
        if a[j] <= pivot:
            i += 1
            a[i], a[j] = a[j], a[i]
    a[i + 1], a[high] = a[high], a[i + 1]
    return i + 1


ALGORITHMS: dict[str, Callable[[list[int]], list[int]]] = {
    "Bubble Sort": bubble_sort,
    "Selection Sort": selection_sort,
    "Insertion Sort": insertion_sort,
    "Merge Sort": merge_sort,
    "Quick Sort": quick_sort,
}


def verify_algorithms() -> None:
    """Verify correctness of all sorting algorithms against Python's built-in sorted()."""
    test_cases = [
        [],
        [42],
        [5, 2, 9, 1, 5, 6],
        [1, 2, 3, 4, 5],
        [5, 4, 3, 2, 1],
        [-3, 0, -1, 7, 2, -3],
    ]
    for name, func in ALGORITHMS.items():
        for case in test_cases:
            result = func(case)
            expected = sorted(case)
            assert result == expected, f"{name} failed on {case}: got {result}, expected {expected}"
    print("All sorting algorithms passed correctness verification.\n")


def measure_time(func: Callable[[list[int]], list[int]], data: list[int]) -> float:
    """Return execution time in milliseconds."""
    start = time.perf_counter()
    func(data)
    end = time.perf_counter()
    return (end - start) * 1000.0


def run_time_analysis() -> None:
    """Benchmark all five sorting algorithms across different sizes and input orders."""
    sizes = [500, 1000, 2000, 3000]
    random.seed(42)

    input_generators: dict[str, Callable[[int], list[int]]] = {
        "Random": lambda n: [random.randint(0, 10000) for _ in range(n)],
        "Sorted (Best for Bubble/Insertion)": lambda n: list(range(n)),
        "Reverse Sorted (Worst Case)": lambda n: list(range(n, 0, -1)),
    }

    for case_name, generator in input_generators.items():
        print(f"=== Input Distribution: {case_name} ===")
        header = f"{'Size (n)':<10} | " + " | ".join(f"{name:<14}" for name in ALGORITHMS)
        print(header)
        print("-" * len(header))

        for n in sizes:
            data = generator(n)
            timings = [f"{measure_time(func, data):>11.3f} ms" for func in ALGORITHMS.values()]
            print(f"{n:<10} | " + " | ".join(timings))
        print()


def print_complexity_table() -> None:
    """Print the theoretical time and space complexity table."""
    print("=== Theoretical Time & Space Complexities ===")
    rows = [
        ("Bubble Sort", "O(n)", "O(n^2)", "O(n^2)", "O(1)"),
        ("Selection Sort", "O(n^2)", "O(n^2)", "O(n^2)", "O(1)"),
        ("Insertion Sort", "O(n)", "O(n^2)", "O(n^2)", "O(1)"),
        ("Merge Sort", "O(n log n)", "O(n log n)", "O(n log n)", "O(n)"),
        ("Quick Sort", "O(n log n)", "O(n log n)", "O(n^2)", "O(log n) avg / O(n) worst"),
    ]
    header = f"{'Algorithm':<15} | {'Best':<10} | {'Average':<10} | {'Worst':<10} | {'Space':<25}"
    print(header)
    print("-" * len(header))
    for alg, best, avg, worst, space in rows:
        print(f"{alg:<15} | {best:<10} | {avg:<10} | {worst:<10} | {space:<25}")
    print()


if __name__ == "__main__":
    verify_algorithms()
    print_complexity_table()
    run_time_analysis()
