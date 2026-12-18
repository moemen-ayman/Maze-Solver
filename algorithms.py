"""Search algorithms (BFS, DFS, A*) for solving a MazeEnvironment.

Each algorithm takes a MazeEnvironment and returns a SearchResult containing:
- whether a path was found
- the final path from Start to Goal
- the exact order of explored cells (for GUI animation)
- performance metrics (steps, explored count, time in ms)
"""

from __future__ import annotations

import heapq
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Set, Tuple

from maze import MazeEnvironment, Position


@dataclass(frozen=True)
class SearchResult:
    """Structured output returned by every search algorithm."""

    algorithm: str
    found: bool
    path: List[Position]
    explored_order: List[Position]
    nodes_explored: int
    path_length: int
    elapsed_ms: float
    guaranteed_optimal: bool


def reconstruct_path(
    came_from: Dict[Position, Optional[Position]],
    goal_cell: Position,
) -> List[Position]:
    """Build the path from Start to Goal by walking backwards through `came_from`."""
    path: List[Position] = []
    current: Optional[Position] = goal_cell

    while current is not None:
        path.append(current)
        current = came_from.get(current)

    path.reverse()
    return path


def manhattan_distance(cell_a: Position, cell_b: Position) -> int:
    """Calculate grid distance |row1 - row2| + |col1 - col2| (heuristic h(n))."""
    row_a, col_a = cell_a
    row_b, col_b = cell_b
    return abs(row_a - row_b) + abs(col_a - col_b)


def _build_result(
    algorithm_name: str,
    start_time: float,
    explored_order: List[Position],
    guaranteed_optimal: bool,
    path: Optional[List[Position]] = None,
) -> SearchResult:
    """Create a SearchResult with elapsed time and step count computed uniformly."""
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    final_path = path if path is not None else []
    found = len(final_path) > 0

    return SearchResult(
        algorithm=algorithm_name,
        found=found,
        path=final_path,
        explored_order=explored_order,
        nodes_explored=len(explored_order),
        path_length=max(0, len(final_path) - 1),
        elapsed_ms=elapsed_ms,
        guaranteed_optimal=guaranteed_optimal,
    )


def bfs(maze: MazeEnvironment) -> SearchResult:
    """Breadth-First Search (FIFO Queue).

    Explores the maze level by level from Start.
    Always finds the shortest path when every step has equal cost.
    """
    start_time = time.perf_counter()
    start_cell = maze.start

    queue: deque[Position] = deque([start_cell])
    visited_cells: Set[Position] = {start_cell}
    came_from: Dict[Position, Optional[Position]] = {start_cell: None}
    explored_order: List[Position] = []

    while queue:
        current_cell = queue.popleft()
        explored_order.append(current_cell)

        if maze.is_goal(current_cell):
            path = reconstruct_path(came_from, current_cell)
            return _build_result("BFS", start_time, explored_order, True, path)

        for next_cell in maze.get_neighbors(current_cell):
            if next_cell not in visited_cells:
                visited_cells.add(next_cell)
                came_from[next_cell] = current_cell
                queue.append(next_cell)

    return _build_result("BFS", start_time, explored_order, True)


def dfs(maze: MazeEnvironment) -> SearchResult:
    """Depth-First Search (LIFO Stack).

    Explores as deep as possible along each branch before backtracking.
    Finds a valid path if one exists, but does not guarantee the shortest path.
    """
    start_time = time.perf_counter()
    start_cell = maze.start

    # Each stack item stores (cell_to_visit, cell_we_came_from)
    stack: List[Tuple[Position, Optional[Position]]] = [(start_cell, None)]
    visited_cells: Set[Position] = set()
    came_from: Dict[Position, Optional[Position]] = {}
    explored_order: List[Position] = []

    while stack:
        current_cell, previous_cell = stack.pop()
        if current_cell in visited_cells:
            continue

        visited_cells.add(current_cell)
        came_from[current_cell] = previous_cell
        explored_order.append(current_cell)

        if maze.is_goal(current_cell):
            path = reconstruct_path(came_from, current_cell)
            return _build_result("DFS", start_time, explored_order, False, path)

        # Push neighbors in reverse order so the first legal direction is popped first
        for next_cell in reversed(maze.get_neighbors(current_cell)):
            if next_cell not in visited_cells:
                stack.append((next_cell, current_cell))

    return _build_result("DFS", start_time, explored_order, False)


def astar(maze: MazeEnvironment) -> SearchResult:
    """A* Search (Priority Queue).

    Ranks cells using f(n) = g(n) + h(n):
    - g(n): exact number of steps taken from Start
    - h(n): Manhattan distance estimate from cell n to Goal
    Guaranteed to find the shortest path while exploring fewer cells than BFS.
    """
    start_time = time.perf_counter()
    start_cell = maze.start
    goal_cell = maze.goal

    # Priority queue items: (estimated_total_cost, tie_breaker, cost_so_far, cell)
    tie_breaker = 0
    initial_total = manhattan_distance(start_cell, goal_cell)
    priority_queue: List[Tuple[int, int, int, Position]] = [
        (initial_total, tie_breaker, 0, start_cell)
    ]

    cost_from_start: Dict[Position, int] = {start_cell: 0}
    came_from: Dict[Position, Optional[Position]] = {start_cell: None}
    closed_cells: Set[Position] = set()
    explored_order: List[Position] = []

    while priority_queue:
        _, _, current_cost, current_cell = heapq.heappop(priority_queue)
        if current_cell in closed_cells:
            continue

        closed_cells.add(current_cell)
        explored_order.append(current_cell)

        if maze.is_goal(current_cell):
            path = reconstruct_path(came_from, current_cell)
            return _build_result("A*", start_time, explored_order, True, path)

        for next_cell in maze.get_neighbors(current_cell):
            if next_cell in closed_cells:
                continue

            new_cost = current_cost + 1
            if new_cost < cost_from_start.get(next_cell, float("inf")):
                cost_from_start[next_cell] = new_cost
                came_from[next_cell] = current_cell
                tie_breaker += 1
                heuristic_cost = manhattan_distance(next_cell, goal_cell)
                estimated_total_cost = new_cost + heuristic_cost
                heapq.heappush(
                    priority_queue,
                    (estimated_total_cost, tie_breaker, new_cost, next_cell),
                )

    return _build_result("A*", start_time, explored_order, True)


ALGORITHMS: Dict[str, Callable[[MazeEnvironment], SearchResult]] = {
    "BFS": bfs,
    "DFS": dfs,
    "A*": astar,
}


def run_algorithm(name: str, maze: MazeEnvironment) -> SearchResult:
    """Run a named search algorithm ('BFS', 'DFS', or 'A*') on `maze`."""
    if name not in ALGORITHMS:
        available = ", ".join(ALGORITHMS.keys())
        raise ValueError(f"Unknown algorithm '{name}'. Available: {available}")
    return ALGORITHMS[name](maze)


def compare_all_algorithms(maze: MazeEnvironment) -> Dict[str, SearchResult]:
    """Run BFS, DFS, and A* on the same maze and return all results."""
    return {name: search_fn(maze) for name, search_fn in ALGORITHMS.items()}
