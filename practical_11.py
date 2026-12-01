"""
Practical 11: Implementation of Floyd-Warshall Algorithm (All-Pairs Shortest Paths)

Time and Space Complexities Summary:
--------------------------------------------------------------------------------
Algorithm      | Time Complexity | Space Complexity
--------------------------------------------------------------------------------
Floyd-Warshall | O(V^3)          | O(V^2)
--------------------------------------------------------------------------------
Where V is the number of vertices. Works on directed/undirected graphs with
negative edge weights (and detects negative-weight cycles).
"""

import random
import time

INF = float("inf")


def _validate_matrix(matrix: list[list[float]]) -> int:
    n = len(matrix)
    for row in matrix:
        if len(row) != n:
            raise ValueError("Adjacency matrix must be square (V x V).")
    return n


def floyd_warshall(
    adj_matrix: list[list[float]],
) -> tuple[list[list[float]], list[list[int | None]]]:
    """
    Compute all-pairs shortest path distances using the Floyd-Warshall algorithm.
    Returns (dist_matrix, next_hop_matrix) for path reconstruction.
    Raises ValueError if a negative-weight cycle exists.
    Time: O(V^3) | Space: O(V^2)
    """
    n = _validate_matrix(adj_matrix)
    dist = [row[:] for row in adj_matrix]
    next_hop: list[list[int | None]] = [[None] * n for _ in range(n)]

    for i in range(n):
        for j in range(n):
            if i == j:
                dist[i][j] = min(0, dist[i][j])
                next_hop[i][j] = i
            elif dist[i][j] != INF:
                next_hop[i][j] = j

    for k in range(n):
        for i in range(n):
            if dist[i][k] == INF:
                continue
            for j in range(n):
                if dist[k][j] == INF:
                    continue
                candidate = dist[i][k] + dist[k][j]
                if candidate < dist[i][j]:
                    dist[i][j] = candidate
                    next_hop[i][j] = next_hop[i][k]

    for i in range(n):
        if dist[i][i] < 0:
            raise ValueError("Graph contains a negative-weight cycle.")

    return dist, next_hop


def reconstruct_path(next_hop: list[list[int | None]], u: int, v: int) -> list[int] | None:
    """Reconstruct shortest path from vertex u to v using next_hop matrix."""
    if next_hop[u][v] is None:
        return None
    path = [u]
    curr = u
    while curr != v:
        nxt = next_hop[curr][v]
        if nxt is None:
            return None
        curr = nxt
        path.append(curr)
    return path


def verify_floyd_warshall() -> None:
    """Verify Floyd-Warshall on standard, negative-edge, unreachable, and negative-cycle cases."""
    # Classic 4-vertex directed graph with a negative edge (no negative cycle)
    graph = [
        [0, 5, INF, 10],
        [INF, 0, 3, INF],
        [INF, INF, 0, 1],
        [INF, INF, INF, 0],
    ]
    dist, nxt = floyd_warshall(graph)
    expected = [
        [0, 5, 8, 9],
        [INF, 0, 3, 4],
        [INF, INF, 0, 1],
        [INF, INF, INF, 0],
    ]
    assert dist == expected, f"Distance mismatch: got {dist}, expected {expected}"
    assert reconstruct_path(nxt, 0, 3) == [0, 1, 2, 3]
    assert reconstruct_path(nxt, 3, 0) is None

    # CLRS 5-vertex graph with negative edges
    clrs = [
        [0, 3, 8, INF, -4],
        [INF, 0, INF, 1, 7],
        [INF, 4, 0, INF, INF],
        [2, INF, -5, 0, INF],
        [INF, INF, INF, 6, 0],
    ]
    clrs_dist, clrs_nxt = floyd_warshall(clrs)
    assert clrs_dist == [
        [0, 1, -3, 2, -4],
        [3, 0, -4, 1, -1],
        [7, 4, 0, 5, 3],
        [2, -1, -5, 0, -2],
        [8, 5, 1, 6, 0],
    ]
    assert reconstruct_path(clrs_nxt, 0, 2) == [0, 4, 3, 2]

    # Negative-weight cycle detection
    neg_cycle = [
        [0, 1, INF],
        [INF, 0, -2],
        [-2, INF, 0],
    ]
    try:
        floyd_warshall(neg_cycle)
        raise AssertionError("Expected ValueError for negative-weight cycle")
    except ValueError:
        pass

    print("Floyd-Warshall algorithm passed correctness verification.\n")


def print_complexity_table() -> None:
    """Print the theoretical time and space complexity table."""
    print("=== Theoretical Time & Space Complexities ===")
    header = f"{'Algorithm':<18} | {'Time Complexity':<16} | {'Space Complexity':<16}"
    print(header)
    print("-" * len(header))
    print(f"{'Floyd-Warshall':<18} | {'O(V^3)':<16} | {'O(V^2)':<16}")
    print()


def _format_matrix(matrix: list[list[float]]) -> None:
    for row in matrix:
        formatted = [f"{'INF' if val == INF else int(val):>5}" for val in row]
        print("  " + " ".join(formatted))


def run_sample_demo() -> None:
    """Display input matrix, shortest-distance matrix, and sample path."""
    graph = [
        [0, 3, 8, INF, -4],
        [INF, 0, INF, 1, 7],
        [INF, 4, 0, INF, INF],
        [2, INF, -5, 0, INF],
        [INF, INF, INF, 6, 0],
    ]
    dist, nxt = floyd_warshall(graph)

    print("=== Sample Floyd-Warshall Output (5-Vertex Graph) ===")
    print("Initial Adjacency Matrix:")
    _format_matrix(graph)
    print("All-Pairs Shortest Distance Matrix:")
    _format_matrix(dist)
    print(f"Shortest Path 0 -> 2: {reconstruct_path(nxt, 0, 2)} (cost = {dist[0][2]})\n")


def run_time_analysis() -> None:
    """Benchmark Floyd-Warshall across increasing vertex counts."""
    random.seed(42)
    vertex_counts = [20, 40, 80, 120]

    print("=== Empirical Time Analysis ===")
    header = f"{'Vertices (V)':<14} | {'Execution Time':<16}"
    print(header)
    print("-" * len(header))

    for n in vertex_counts:
        mat = [[INF] * n for _ in range(n)]
        for i in range(n):
            mat[i][i] = 0
            for j in range(n):
                if i != j and random.random() < 0.35:
                    mat[i][j] = random.randint(1, 50)

        t0 = time.perf_counter()
        floyd_warshall(mat)
        t1 = time.perf_counter()
        print(f"{n:<14} | {(t1 - t0) * 1000:>13.3f} ms")
    print()


if __name__ == "__main__":
    verify_floyd_warshall()
    print_complexity_table()
    run_sample_demo()
    run_time_analysis()
