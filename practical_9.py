"""
Practical 9: Implementation of Prim's Algorithm (Minimum Spanning Tree)

Time and Space Complexities Summary:
--------------------------------------------------------------------------------
Implementation               | Time Complexity   | Space Complexity
--------------------------------------------------------------------------------
Prim's (Binary Heap + List)  | O((V + E) log V)  | O(V + E)
--------------------------------------------------------------------------------
Where V = number of vertices, E = number of edges.
For a connected graph, E >= V - 1, so time complexity is commonly written O(E log V).
"""

import heapq
import random
import time
from typing import Hashable, TypeVar

T = TypeVar("T", bound=Hashable)


class WeightedGraph:
    """Undirected weighted graph implemented using an adjacency list."""

    def __init__(self) -> None:
        self.adj: dict[T, list[tuple[T, float]]] = {}

    def add_vertex(self, vertex: T) -> None:
        if vertex not in self.adj:
            self.adj[vertex] = []

    def add_edge(self, u: T, v: T, weight: float) -> None:
        self.add_vertex(u)
        self.add_vertex(v)
        self.adj[u].append((v, weight))
        self.adj[v].append((u, weight))


def prim_mst(graph: WeightedGraph, start: T | None = None) -> tuple[float, list[tuple[T, T, float]]]:
    """
    Find a Minimum Spanning Tree (MST) of a connected undirected weighted graph
    using Prim's algorithm with a binary min-heap.
    Returns (total_mst_weight, list_of_mst_edges_as_(u, v, weight)).
    Time: O((V + E) log V) | Space: O(V + E)
    """
    if not graph.adj:
        return 0, []

    if start is None:
        start = next(iter(graph.adj))
    elif start not in graph.adj:
        raise KeyError(f"Start vertex {start!r} not in graph.")

    visited: set[T] = {start}
    min_heap: list[tuple[float, int, T, T]] = []
    mst_edges: list[tuple[T, T, float]] = []
    total_weight: float = 0
    tie_breaker = 0

    for neighbor, weight in graph.adj[start]:
        heapq.heappush(min_heap, (weight, tie_breaker, start, neighbor))
        tie_breaker += 1

    while min_heap and len(visited) < len(graph.adj):
        weight, _, u, v = heapq.heappop(min_heap)
        if v in visited:
            continue

        visited.add(v)
        mst_edges.append((u, v, weight))
        total_weight += weight

        for neighbor, next_weight in graph.adj[v]:
            if neighbor not in visited:
                heapq.heappush(min_heap, (next_weight, tie_breaker, v, neighbor))
                tie_breaker += 1

    if len(visited) != len(graph.adj):
        raise ValueError("Graph is disconnected; a spanning tree does not exist.")

    return total_weight, mst_edges


def build_sample_graph() -> WeightedGraph:
    """Build a classic 9-vertex weighted graph (CLRS MST example, total weight = 37)."""
    g = WeightedGraph()
    edges = [
        ("a", "b", 4),
        ("a", "h", 8),
        ("b", "c", 8),
        ("b", "h", 11),
        ("c", "d", 7),
        ("c", "f", 4),
        ("c", "i", 2),
        ("d", "e", 9),
        ("d", "f", 14),
        ("e", "f", 10),
        ("f", "g", 2),
        ("g", "h", 1),
        ("g", "i", 6),
        ("h", "i", 7),
    ]
    for u, v, w in edges:
        g.add_edge(u, v, w)
    return g


def verify_prim() -> None:
    """Verify Prim's algorithm on empty, small, textbook, and disconnected graphs."""
    empty_g = WeightedGraph()
    assert prim_mst(empty_g) == (0, [])

    tri = WeightedGraph()
    tri.add_edge(1, 2, 1)
    tri.add_edge(2, 3, 2)
    tri.add_edge(1, 3, 10)
    w, edges = prim_mst(tri, start=1)
    assert w == 3 and len(edges) == 2

    clrs = build_sample_graph()
    total_w, mst = prim_mst(clrs, start="a")
    assert total_w == 37, f"Expected MST weight 37, got {total_w}"
    assert len(mst) == len(clrs.adj) - 1

    disconnected = WeightedGraph()
    disconnected.add_edge("x", "y", 5)
    disconnected.add_vertex("z")
    try:
        prim_mst(disconnected, start="x")
        raise AssertionError("Expected ValueError for disconnected graph")
    except ValueError:
        pass

    print("Prim's MST algorithm passed correctness verification.\n")


def print_complexity_table() -> None:
    """Print the theoretical time and space complexity table."""
    print("=== Theoretical Time & Space Complexities ===")
    header = f"{'Implementation':<30} | {'Time Complexity':<18} | {'Space Complexity':<16}"
    print(header)
    print("-" * len(header))
    print(f"{'Prim (Binary Heap + Adj List)':<30} | {'O((V + E) log V)':<18} | {'O(V + E)':<16}")
    print()


def run_sample_demo() -> None:
    """Display MST edges and total weight for the sample graph."""
    g = build_sample_graph()
    total_weight, mst_edges = prim_mst(g, start="a")

    print("=== Sample Prim's MST Output (Start = 'a') ===")
    for u, v, w in mst_edges:
        print(f"  Edge ({u} -- {v}) : weight = {w}")
    print(f"Total MST Weight: {total_weight}\n")


def run_time_analysis() -> None:
    """Benchmark Prim's algorithm on connected random weighted graphs."""
    random.seed(42)
    sizes = [200, 500, 1000, 2000]

    print("=== Empirical Time Analysis ===")
    header = f"{'Vertices (V)':<14} | {'Edges (E)':<12} | {'Execution Time':<16}"
    print(header)
    print("-" * len(header))

    for v in sizes:
        g = WeightedGraph()
        edge_count = 0
        # Ensure connectivity via a spanning path, then add extra random edges
        for i in range(v - 1):
            g.add_edge(i, i + 1, random.randint(1, 100))
            edge_count += 1
        for _ in range(3 * v):
            a = random.randrange(v)
            b = random.randrange(v)
            if a != b:
                g.add_edge(a, b, random.randint(1, 100))
                edge_count += 1

        start_t = time.perf_counter()
        prim_mst(g, start=0)
        end_t = time.perf_counter()

        print(f"{v:<14} | {edge_count:<12} | {(end_t - start_t) * 1000:>13.3f} ms")
    print()


if __name__ == "__main__":
    verify_prim()
    print_complexity_table()
    run_sample_demo()
    run_time_analysis()
