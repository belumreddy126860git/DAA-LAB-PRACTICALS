"""
Practical 10: Implementation of Kruskal's Algorithm (Minimum Spanning Tree)

Time and Space Complexities Summary:
--------------------------------------------------------------------------------
Algorithm                          | Time Complexity | Space Complexity
--------------------------------------------------------------------------------
Kruskal's (Sorting + Union-Find)   | O(E log E)      | O(V + E)
--------------------------------------------------------------------------------
Where V = number of vertices, E = number of edges.
Since E <= V^2, O(E log E) is equivalent to O(E log V).
Union-Find with path compression and union by rank runs in ~O(alpha(V)) per op.
"""

import random
import time
from typing import Hashable, Iterable, TypeVar

T = TypeVar("T", bound=Hashable)


class DisjointSet:
    """Disjoint Set Union (Union-Find) with path compression and union by rank."""

    def __init__(self, elements: Iterable[T]) -> None:
        self.parent: dict[T, T] = {elem: elem for elem in elements}
        self.rank: dict[T, int] = {elem: 0 for elem in elements}

    def find(self, x: T) -> T:
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a: T, b: T) -> bool:
        """Merge sets containing a and b. Returns True if merged, False if already in same set."""
        root_a = self.find(a)
        root_b = self.find(b)
        if root_a == root_b:
            return False

        if self.rank[root_a] < self.rank[root_b]:
            self.parent[root_a] = root_b
        elif self.rank[root_a] > self.rank[root_b]:
            self.parent[root_b] = root_a
        else:
            self.parent[root_b] = root_a
            self.rank[root_a] += 1
        return True


class EdgeListGraph:
    """Undirected weighted graph represented by a vertex set and an edge list."""

    def __init__(self) -> None:
        self.vertices: set[T] = set()
        self.edges: list[tuple[T, T, float]] = []

    def add_vertex(self, vertex: T) -> None:
        self.vertices.add(vertex)

    def add_edge(self, u: T, v: T, weight: float) -> None:
        self.vertices.add(u)
        self.vertices.add(v)
        self.edges.append((u, v, weight))


def kruskal_mst(graph: EdgeListGraph) -> tuple[float, list[tuple[T, T, float]]]:
    """
    Find a Minimum Spanning Tree (MST) of a connected undirected weighted graph
    using Kruskal's algorithm.
    Returns (total_mst_weight, list_of_mst_edges_as_(u, v, weight)).
    Time: O(E log E) | Space: O(V + E)
    """
    if not graph.vertices:
        return 0, []

    sorted_edges = sorted(graph.edges, key=lambda edge: edge[2])
    dsu = DisjointSet(graph.vertices)

    mst_edges: list[tuple[T, T, float]] = []
    total_weight: float = 0
    target_edges = len(graph.vertices) - 1

    for u, v, weight in sorted_edges:
        if dsu.union(u, v):
            mst_edges.append((u, v, weight))
            total_weight += weight
            if len(mst_edges) == target_edges:
                break

    if len(mst_edges) != target_edges:
        raise ValueError("Graph is disconnected; a spanning tree does not exist.")

    return total_weight, mst_edges


def build_sample_graph() -> EdgeListGraph:
    """Build the classic 9-vertex weighted graph (CLRS MST example, total weight = 37)."""
    g = EdgeListGraph()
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


def verify_kruskal() -> None:
    """Verify Kruskal's algorithm on empty, small, textbook, and disconnected graphs."""
    empty_g = EdgeListGraph()
    assert kruskal_mst(empty_g) == (0, [])

    tri = EdgeListGraph()
    tri.add_edge(1, 2, 1)
    tri.add_edge(2, 3, 2)
    tri.add_edge(1, 3, 10)
    w, edges = kruskal_mst(tri)
    assert w == 3 and len(edges) == 2

    clrs = build_sample_graph()
    total_w, mst = kruskal_mst(clrs)
    assert total_w == 37, f"Expected MST weight 37, got {total_w}"
    assert len(mst) == len(clrs.vertices) - 1

    disconnected = EdgeListGraph()
    disconnected.add_edge("x", "y", 5)
    disconnected.add_vertex("z")
    try:
        kruskal_mst(disconnected)
        raise AssertionError("Expected ValueError for disconnected graph")
    except ValueError:
        pass

    print("Kruskal's MST algorithm passed correctness verification.\n")


def print_complexity_table() -> None:
    """Print the theoretical time and space complexity table."""
    print("=== Theoretical Time & Space Complexities ===")
    header = f"{'Algorithm':<34} | {'Time Complexity':<16} | {'Space Complexity':<16}"
    print(header)
    print("-" * len(header))
    print(f"{'Kruskal (Sorting + Union-Find)':<34} | {'O(E log E)':<16} | {'O(V + E)':<16}")
    print()


def run_sample_demo() -> None:
    """Display MST edges and total weight for the sample graph."""
    g = build_sample_graph()
    total_weight, mst_edges = kruskal_mst(g)

    print("=== Sample Kruskal's MST Output ===")
    for u, v, w in mst_edges:
        print(f"  Edge ({u} -- {v}) : weight = {w}")
    print(f"Total MST Weight: {total_weight}\n")


def run_time_analysis() -> None:
    """Benchmark Kruskal's algorithm on connected random weighted graphs."""
    random.seed(42)
    sizes = [200, 500, 1000, 2000]

    print("=== Empirical Time Analysis ===")
    header = f"{'Vertices (V)':<14} | {'Edges (E)':<12} | {'Execution Time':<16}"
    print(header)
    print("-" * len(header))

    for v in sizes:
        g = EdgeListGraph()
        for i in range(v - 1):
            g.add_edge(i, i + 1, random.randint(1, 100))
        for _ in range(3 * v):
            a = random.randrange(v)
            b = random.randrange(v)
            if a != b:
                g.add_edge(a, b, random.randint(1, 100))

        start_t = time.perf_counter()
        kruskal_mst(g)
        end_t = time.perf_counter()

        print(f"{v:<14} | {len(g.edges):<12} | {(end_t - start_t) * 1000:>13.3f} ms")
    print()


if __name__ == "__main__":
    verify_kruskal()
    print_complexity_table()
    run_sample_demo()
    run_time_analysis()
