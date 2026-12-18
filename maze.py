"""Maze environment representation, validation, and procedural generation."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterable, List, Optional, Set, Tuple

Position = Tuple[int, int]  # (row, col)


class MazeValidationError(ValueError):
    """Raised when an invalid maze configuration or action is attempted."""


@dataclass(frozen=True)
class Action:
    """Represents a legal movement action on the 2D grid."""

    name: str
    delta_row: int
    delta_col: int


LEGAL_ACTIONS: Tuple[Action, ...] = (
    Action("UP", -1, 0),
    Action("RIGHT", 0, 1),
    Action("DOWN", 1, 0),
    Action("LEFT", 0, -1),
)


class MazeEnvironment:
    """2D grid maze environment with state representation and input validation.

    States are `(row, col)` tuples.
    Cells can be free (`False` in `walls`) or blocked (`True` in `walls`).
    """

    MIN_SIZE = 5
    MAX_SIZE = 50

    def __init__(
        self,
        rows: int = 15,
        cols: int = 21,
        start: Optional[Position] = None,
        goal: Optional[Position] = None,
    ) -> None:
        self.validate_dimensions(rows, cols)
        self.rows: int = rows
        self.cols: int = cols
        self.walls: Set[Position] = set()

        self.start: Position = start if start is not None else (1, 1)
        self.goal: Position = goal if goal is not None else (rows - 2, cols - 2)
        self.validate_position(self.start, "Start")
        self.validate_position(self.goal, "Goal")
        if self.start == self.goal:
            raise MazeValidationError("Start and Goal positions must be different.")

    @classmethod
    def validate_dimensions(cls, rows: int, cols: int) -> None:
        """Validate that grid dimensions are within supported bounds."""
        if not isinstance(rows, int) or not isinstance(cols, int):
            raise MazeValidationError("Grid dimensions must be integers.")
        if not (cls.MIN_SIZE <= rows <= cls.MAX_SIZE and cls.MIN_SIZE <= cols <= cls.MAX_SIZE):
            raise MazeValidationError(
                f"Grid dimensions must be between {cls.MIN_SIZE} and {cls.MAX_SIZE}."
            )

    def in_bounds(self, pos: Position) -> bool:
        """Return True if `pos` is inside the grid."""
        r, c = pos
        return 0 <= r < self.rows and 0 <= c < self.cols

    def validate_position(self, pos: Position, label: str = "Position") -> None:
        """Raise MazeValidationError if `pos` is out of bounds."""
        if not self.in_bounds(pos):
            raise MazeValidationError(
                f"{label} {pos} is out of bounds for {self.rows}x{self.cols} grid."
            )

    def is_wall(self, pos: Position) -> bool:
        """Return True if `pos` is a wall."""
        return pos in self.walls

    def is_goal(self, state: Position) -> bool:
        """Goal test: return True if `state` equals the goal position."""
        return state == self.goal

    def set_wall(self, pos: Position, is_wall: bool = True) -> None:
        """Place or remove a wall at `pos`, rejecting Start/Goal cells."""
        self.validate_position(pos, "Cell")
        if is_wall and (pos == self.start or pos == self.goal):
            raise MazeValidationError("Cannot place a wall on the Start or Goal cell.")
        if is_wall:
            self.walls.add(pos)
        else:
            self.walls.discard(pos)

    def set_start(self, pos: Position) -> None:
        """Move Start to `pos` if valid and not equal to Goal."""
        self.validate_position(pos, "Start")
        if pos == self.goal:
            raise MazeValidationError("Start cannot be placed on the Goal cell.")
        self.walls.discard(pos)
        self.start = pos

    def set_goal(self, pos: Position) -> None:
        """Move Goal to `pos` if valid and not equal to Start."""
        self.validate_position(pos, "Goal")
        if pos == self.start:
            raise MazeValidationError("Goal cannot be placed on the Start cell.")
        self.walls.discard(pos)
        self.goal = pos

    def clear_walls(self) -> None:
        """Remove all walls from the maze."""
        self.walls.clear()

    def get_legal_actions(self, state: Position) -> List[Action]:
        """Return all legal movement actions from `state`."""
        self.validate_position(state, "State")
        actions: List[Action] = []
        r, c = state
        for action in LEGAL_ACTIONS:
            nxt = (r + action.delta_row, c + action.delta_col)
            if self.in_bounds(nxt) and not self.is_wall(nxt):
                actions.append(action)
        return actions

    def get_neighbors(self, state: Position) -> List[Position]:
        """Transition model: return all reachable next states from `state`."""
        r, c = state
        return [
            (r + action.delta_row, c + action.delta_col)
            for action in self.get_legal_actions(state)
        ]

    def generate_random_maze(self, wall_density: float = 0.28, seed: Optional[int] = None) -> None:
        """Generate a random obstacle maze while keeping Start and Goal clear."""
        if not (0.0 <= wall_density <= 0.7):
            raise MazeValidationError("Wall density must be between 0.0 and 0.7.")
        rng = random.Random(seed)
        self.walls.clear()
        for r in range(self.rows):
            for c in range(self.cols):
                pos = (r, c)
                if pos in (self.start, self.goal):
                    continue
                if rng.random() < wall_density:
                    self.walls.add(pos)

    def generate_dfs_maze(self, seed: Optional[int] = None) -> None:
        """Generate a classic carved-corridor maze using randomized recursive backtracking."""
        rng = random.Random(seed)
        self.walls = {
            (r, c) for r in range(self.rows) for c in range(self.cols)
        }

        start_r = self.start[0] if self.start[0] % 2 == 1 else max(1, self.start[0] - 1)
        start_c = self.start[1] if self.start[1] % 2 == 1 else max(1, self.start[1] - 1)
        origin = (start_r, start_c)
        self.walls.discard(origin)

        stack: List[Position] = [origin]
        while stack:
            r, c = stack[-1]
            candidates: List[Tuple[Position, Position]] = []
            for dr, dc in ((-2, 0), (0, 2), (2, 0), (0, -2)):
                nr, nc = r + dr, c + dc
                if 1 <= nr < self.rows - 1 and 1 <= nc < self.cols - 1 and (nr, nc) in self.walls:
                    candidates.append(((r + dr // 2, c + dc // 2), (nr, nc)))
            if candidates:
                wall_between, nxt = rng.choice(candidates)
                self.walls.discard(wall_between)
                self.walls.discard(nxt)
                stack.append(nxt)
            else:
                stack.pop()

        # Ensure Start and Goal and one adjacent cell each are open.
        for endpoint in (self.start, self.goal):
            self.walls.discard(endpoint)
            for dr, dc in ((-1, 0), (0, 1), (1, 0), (0, -1)):
                adj = (endpoint[0] + dr, endpoint[1] + dc)
                if 0 < adj[0] < self.rows - 1 and 0 < adj[1] < self.cols - 1:
                    self.walls.discard(adj)
                    break

    def load_walls(self, wall_positions: Iterable[Position]) -> None:
        """Replace current walls with a validated iterable of positions."""
        new_walls: Set[Position] = set()
        for pos in wall_positions:
            self.validate_position(pos, "Wall")
            if pos in (self.start, self.goal):
                raise MazeValidationError("Wall positions cannot overlap Start or Goal.")
            new_walls.add(pos)
        self.walls = new_walls
