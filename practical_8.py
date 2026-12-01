"""
Practical 8: Implementation of Graph and Searching Algorithms (DFS and BFS)

Time and Space Complexities Summary:
--------------------------------------------------------------------------------
Algorithm       | Time Complexity | Space Complexity (Traversal)
--------------------------------------------------------------------------------
BFS (Queue)     | O(V + E)        | O(V)
DFS (Recursive) | O(V + E)        | O(V) (Call stack + visited)
DFS (Iterative) | O(V + E)        | O(V) (Explicit stack + visited)
--------------------------------------------------------------------------------
Where V = number of vertices, E = number of edges (Adjacency List representation).
"""

from collections import deque
import time
from typing import Hashable, TypeVar

T = TypeVar("T", bound=Hashable)


class Graph:
    """Graph implemented using an adjacency list (supports directed and undirected)."""

    def __init__(self, directed: bool = False) -> None:
        self.directed = directed
        self.adj: dict[T, list[T]] = {}

    def add_vertex(self, vertex: T) -> None:
        if vertex not in self.adj:
            self.adj[vertex] = []

    def add_edge(self, u: T, v: T) -> None:
        self.add_vertex(u)
        self.add_vertex(v)
        self.adj[u].append(v)
        if not self.directed:
            self.adj[v].append(u)

    def bfs(self, start: T) -> list[T]:
        """
        Perform Breadth-First Search starting from `start`.
        Returns vertices in BFS visitation order.
        Time: O(V + E) | Space: O(V)
        """
        if start not in self.adj:
            raise KeyError(f"Start vertex {start!r} not in graph.")

        visited: set[T] = {start}
        queue: deque[T] = deque([start])
        order: list[T] = []

        while queue:
            node = queue.popleft()
            order.append(node)
            for neighbor in self.adj[node]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)

        return order

    def dfs_recursive(self, start: T) -> list[T]:
        """
        Perform Depth-First Search recursively starting from `start`.
        Returns vertices in DFS visitation order.
        Time: O(V + E) | Space: O(V)
        """
        if start not in self.adj:
            raise KeyError(f"Start vertex {start!r} not in graph.")

        visited: set[T] = set()
        order: list[T] = []

        def _dfs(node: T) -> None:
            visited.add(node)
            order.append(node)
            for neighbor in self.adj[node]:
                if neighbor not in visited:
                    _dfs(neighbor)

        _dfs(start)
        return order

    def dfs_iterative(self, start: T) -> list[T]:
        """
        Perform Depth-First Search iteratively using an explicit stack.
        Pushes neighbors in reverse order to match recursive traversal order.
        Time: O(V + E) | Space: O(V)
        """
        if start not in self.adj:
            raise KeyError(f"Start vertex {start!r} not in graph.")

        visited: set[T] = set()
        stack: list[T] = [start]
        order: list[T] = []

        while stack:
            node = stack.pop()
            if node in visited:
                continue
            visited.add(node)
            order.append(node)
            for neighbor in reversed(self.adj[node]):
                if neighbor not in visited:
                    stack.append(neighbor)

        return order

    def bfs_search_path(self, start: T, target: T) -> list[T] | None:
        """
        Find a shortest path (fewest edges) from `start` to `target` using BFS.
        Returns the path as a list of vertices, or None if unreachable.
        """
        if start not in self.adj or target not in self.adj:
            return None
        if start == target:
            return [start]

        visited: set[T] = {start}
        parent: dict[T, T | None] = {start: None}
        queue: deque[T] = deque([start])

        while queue:
            node = queue.popleft()
            for neighbor in self.adj[node]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    parent[neighbor] = node
                    if neighbor == target:
                        return _reconstruct_path(parent, target)
                    queue.append(neighbor)

        return None


def _reconstruct_path(parent: dict[T, T | None], target: T) -> list[T]:
    path: list[T] = []
    curr: T | None = target
    while curr is not None:
        path.append(curr)
        curr = parent[curr]
    path.reverse()
    return path


def build_sample_graph() -> Graph:
    """Create a sample undirected graph with cycles for demonstration."""
    g = Graph(directed=False)
    edges = [
        ("A", "B"),
        ("A", "C"),
        ("B", "D"),
        ("B", "E"),
        ("C", "F"),
        ("E", "F"),
    ]
    for u, v in edges:
        g.add_edge(u, v)
    return g


def verify_graph_search() -> None:
    """Verify BFS, recursive/iterative DFS, shortest path, and directed graphs."""
    g = build_sample_graph()
    assert g.bfs("A") == ["A", "B", "C", "D", "E", "F"]
    assert g.dfs_recursive("A") == ["A", "B", "D", "E", "F", "C"]
    assert g.dfs_iterative("A") == ["A", "B", "D", "E", "F", "C"]
    assert g.bfs_search_path("A", "F") == ["A", "C", "F"]

    dg = Graph(directed=True)
    dg.add_edge(1, 2)
    dg.add_edge(2, 3)
    dg.add_vertex(4)
    assert dg.bfs(1) == [1, 2, 3]
    assert dg.dfs_iterative(1) == [1, 2, 3]
    assert dg.bfs_search_path(1, 4) is None

    print("Graph BFS and DFS implementations passed correctness verification.\n")


def print_complexity_table() -> None:
    """Print the theoretical time and space complexity table."""
    print("=== Theoretical Time & Space Complexities ===")
    header = f"{'Algorithm':<18} | {'Time Complexity':<16} | {'Space Complexity':<16}"
    print(header)
    print("-" * len(header))
    print(f"{'BFS (Queue)':<18} | {'O(V + E)':<16} | {'O(V)':<16}")
    print(f"{'DFS (Recursive)':<18} | {'O(V + E)':<16} | {'O(V)':<16}")
    print(f"{'DFS (Iterative)':<18} | {'O(V + E)':<16} | {'O(V)':<16}")
    print()


def run_sample_demo() -> None:
    """Display BFS, DFS, and shortest path on the sample graph."""
    g = build_sample_graph()
    print("=== Sample Graph Traversals (Start = 'A') ===")
    print(f"Adjacency List : {g.adj}")
    print(f"BFS Order      : {g.bfs('A')}")
    print(f"DFS (Recursive): {g.dfs_recursive('A')}")
    print(f"DFS (Iterative): {g.dfs_iterative('A')}")
    print(f"Shortest Path A -> F (BFS): {g.bfs_search_path('A', 'F')}\n")


def run_time_analysis() -> None:
    """Benchmark BFS and iterative DFS on grid-like graphs of increasing size."""
    sizes = [500, 1000, 2000, 5000]

    print("=== Empirical Time Analysis (BFS vs DFS) ===")
    header = f"{'Vertices (V)':<14} | {'Edges (E)':<12} | {'BFS (ms)':<12} | {'DFS Iter (ms)':<14}"
    print(header)
    print("-" * len(header))

    for v in sizes:
        g = Graph(directed=False)
        edge_count = 0
        for i in range(v - 1):
            g.add_edge(i, i + 1)
            edge_count += 1
            if i + 2 < v:
                g.add_edge(i, i + 2)
                edge_count += 1

        t0 = time.perf_counter()
        g.bfs(0)
        t1 = time.perf_counter()
        g.dfs_iterative(0)
        t2 = time.perf_counter()

        print(f"{v:<14} | {edge_count:<12} | {(t1 - t0) * 1000:>9.3f} ms | {(t2 - t1) * 1000:>11.3f} ms")
    print()


if __name__ == "__main__":
    verify_graph_search()
    print_complexity_table()
    run_sample_demo()
    run_time_analysis()
