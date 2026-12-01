"""
Practical 3: Implementation and Time Analysis of Max-Heap Sort Algorithm

Time and Space Complexities Summary:
--------------------------------------------------------------------------------
Algorithm | Best Case  | Average Case | Worst Case | Space Complexity
--------------------------------------------------------------------------------
Heap Sort | O(n log n) | O(n log n)   | O(n log n) | O(1) (In-place)
--------------------------------------------------------------------------------
Note: Building the initial max-heap takes O(n) time, and extracting n elements
while restoring the heap property takes O(n log n) time.
"""

import random
import time
from typing import Callable


def max_heapify(a: list[int], heap_size: int, root_idx: int) -> None:
    """
    Restore the max-heap property for the subtree rooted at root_idx,
    assuming its left and right subtrees are already valid max-heaps.
    Iterative implementation keeps auxiliary space O(1).
    """
    i = root_idx
    while True:
        largest = i
        left = 2 * i + 1
        right = 2 * i + 2

        if left < heap_size and a[left] > a[largest]:
            largest = left
        if right < heap_size and a[right] > a[largest]:
            largest = right

        if largest == i:
            break

        a[i], a[largest] = a[largest], a[i]
        i = largest


def build_max_heap(a: list[int]) -> None:
    """Rearrange list a in-place into a valid max-heap in O(n) time."""
    n = len(a)
    for i in range(n // 2 - 1, -1, -1):
        max_heapify(a, n, i)


def heap_sort(arr: list[int]) -> list[int]:
    """
    Sort a copy of the list in ascending order using Max-Heap Sort.
    Time: Best O(n log n), Average O(n log n), Worst O(n log n)
    Space: O(1) auxiliary (in-place on the working list)
    """
    a = arr.copy()
    n = len(a)

    build_max_heap(a)

    for end in range(n - 1, 0, -1):
        a[0], a[end] = a[end], a[0]
        max_heapify(a, end, 0)

    return a


def verify_heap_sort() -> None:
    """Verify max-heap property of build_max_heap and sorting correctness of heap_sort."""
    sample = [4, 10, 3, 5, 1, 8, 7]
    heap = sample.copy()
    build_max_heap(heap)
    for i in range(len(heap)):
        left = 2 * i + 1
        right = 2 * i + 2
        if left < len(heap):
            assert heap[i] >= heap[left], f"Max-heap property violated at {i} vs left {left}"
        if right < len(heap):
            assert heap[i] >= heap[right], f"Max-heap property violated at {i} vs right {right}"

    test_cases = [
        [],
        [42],
        [5, 2, 9, 1, 5, 6],
        [1, 2, 3, 4, 5],
        [5, 4, 3, 2, 1],
        [-3, 0, -1, 7, 2, -3],
    ]
    for case in test_cases:
        result = heap_sort(case)
        expected = sorted(case)
        assert result == expected, f"Heap Sort failed on {case}: got {result}, expected {expected}"

    print("Max-Heap construction and Heap Sort passed correctness verification.\n")


def print_complexity_table() -> None:
    """Print the theoretical time and space complexity table."""
    print("=== Theoretical Time & Space Complexities ===")
    header = f"{'Algorithm':<12} | {'Best':<10} | {'Average':<12} | {'Worst':<10} | {'Space':<15}"
    print(header)
    print("-" * len(header))
    print(f"{'Heap Sort':<12} | {'O(n log n)':<10} | {'O(n log n)':<12} | {'O(n log n)':<10} | {'O(1) (In-place)':<15}")
    print()


def measure_time_ms(data: list[int]) -> float:
    """Return execution time of heap_sort in milliseconds."""
    start = time.perf_counter()
    heap_sort(data)
    end = time.perf_counter()
    return (end - start) * 1000.0


def run_time_analysis() -> None:
    """Benchmark Max-Heap Sort across varying input sizes and distributions."""
    sizes = [1000, 5000, 10000, 20000]
    random.seed(42)

    distributions: dict[str, Callable[[int], list[int]]] = {
        "Random": lambda n: [random.randint(0, 100000) for _ in range(n)],
        "Sorted": lambda n: list(range(n)),
        "Reverse Sorted": lambda n: list(range(n, 0, -1)),
    }

    print("=== Empirical Time Analysis of Max-Heap Sort ===")
    header = f"{'Size (n)':<10} | " + " | ".join(f"{name:<15}" for name in distributions)
    print(header)
    print("-" * len(header))

    for n in sizes:
        row = []
        for generator in distributions.values():
            data = generator(n)
            row.append(f"{measure_time_ms(data):>12.3f} ms")
        print(f"{n:<10} | " + " | ".join(row))
    print()


if __name__ == "__main__":
    verify_heap_sort()
    print_complexity_table()
    run_time_analysis()
