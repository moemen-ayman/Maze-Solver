# AI Maze Solver (BFS | DFS | A*)

An interactive Artificial Intelligence Maze Solver built with Python and Tkinter, demonstrating problem representation, search algorithms, and visual comparison.

## 1. Problem & Environment Design
- **Objective:** Navigate an agent from a **Start (`S`)** cell to a **Goal (`G`)** cell through a 2D grid while avoiding walls.
- **State Representation:** Each state is a `(row, col)` tuple on a `rows × cols` grid. Walls are stored in a `set` of `(row, col)` coordinates in `MazeEnvironment` (`maze.py`).
- **Initial State:** `env.start` (default `(1, 1)`).
- **Goal / Terminal Test:** `env.is_goal(state)` returns `True` when `state == env.goal`.
- **Legal Actions:** `UP (-1, 0)`, `RIGHT (0, 1)`, `DOWN (1, 0)`, `LEFT (0, -1)`. Actions moving out of bounds or into walls are filtered out by `get_legal_actions()`.
- **Input Validation:** `MazeEnvironment` raises `MazeValidationError` for out-of-bounds coordinates, invalid grid sizes, placing walls on Start/Goal, or placing Start and Goal on the same cell.

## 2. Implemented AI Algorithms (`algorithms.py`)
1. **Breadth-First Search (BFS):** Uses a FIFO `deque` to explore level-by-level. Guaranteed to find the shortest path on unit-cost grids.
2. **Depth-First Search (DFS):** Uses a LIFO stack to explore deep paths first. Uses less memory on some graphs, but does **not** guarantee the shortest path.
3. **A* Search (`A*`):** Uses a priority queue ordered by $f(n) = g(n) + h(n)$, where $g(n)$ is the path cost from Start and $h(n)$ is the **Manhattan distance** to Goal. Guaranteed optimal and typically explores far fewer nodes than BFS.

## 3. Project Structure
- `maze.py`: `MazeEnvironment`, legal actions, input validation, and maze generators.
- `algorithms.py`: `bfs`, `dfs`, `astar`, `SearchResult`, and `compare_all_algorithms`.
- `gui.py`: Interactive Tkinter GUI (`MazeSolverGUI`) with step-by-step animation, wall drawing, Start/Goal placement, and side-by-side comparison table.
- `main.py`: Application entry point.
- `tests/test_maze_solver.py`: Automated unit tests.

## 4. How to Run
Run the GUI application:
```bash
python main.py
```

Run the unit tests:
```bash
python -m unittest discover -s tests -v
```
