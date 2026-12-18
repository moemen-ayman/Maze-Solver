"""Unit tests for MazeEnvironment and search algorithms (BFS, DFS, A*)."""

import unittest

from algorithms import astar, bfs, compare_all_algorithms, dfs
from maze import MazeEnvironment, MazeValidationError


class TestMazeEnvironment(unittest.TestCase):
    def test_validation_rejects_invalid_dimensions(self) -> None:
        with self.assertRaises(MazeValidationError):
            MazeEnvironment(rows=3, cols=10)
        with self.assertRaises(MazeValidationError):
            MazeEnvironment(rows=10, cols=100)

    def test_validation_rejects_wall_on_start_or_goal(self) -> None:
        env = MazeEnvironment(rows=7, cols=7, start=(1, 1), goal=(5, 5))
        with self.assertRaises(MazeValidationError):
            env.set_wall((1, 1), True)
        with self.assertRaises(MazeValidationError):
            env.set_wall((5, 5), True)

    def test_validation_rejects_same_start_and_goal(self) -> None:
        env = MazeEnvironment(rows=7, cols=7, start=(1, 1), goal=(5, 5))
        with self.assertRaises(MazeValidationError):
            env.set_start((5, 5))
        with self.assertRaises(MazeValidationError):
            env.set_goal((1, 1))


class TestSearchAlgorithms(unittest.TestCase):
    def _build_sample_maze(self) -> MazeEnvironment:
        env = MazeEnvironment(rows=6, cols=6, start=(0, 0), goal=(5, 5))
        walls = {
            (0, 1), (1, 1), (2, 1), (3, 1),
            (3, 3), (4, 3), (5, 3),
            (1, 4), (2, 4),
        }
        env.load_walls(walls)
        return env

    def _assert_valid_path(self, env: MazeEnvironment, path: list[tuple[int, int]]) -> None:
        self.assertGreaterEqual(len(path), 2)
        self.assertEqual(path[0], env.start)
        self.assertEqual(path[-1], env.goal)
        for a, b in zip(path, path[1:]):
            self.assertIn(b, env.get_neighbors(a))
            self.assertFalse(env.is_wall(b))

    def test_all_algorithms_find_valid_path_and_bfs_astar_are_optimal(self) -> None:
        env = self._build_sample_maze()
        results = compare_all_algorithms(env)

        for name, res in results.items():
            with self.subTest(algorithm=name):
                self.assertTrue(res.found)
                self._assert_valid_path(env, res.path)
                self.assertEqual(res.path_length, len(res.path) - 1)

        self.assertEqual(results["BFS"].path_length, results["A*"].path_length)
        self.assertLessEqual(results["BFS"].path_length, results["DFS"].path_length)
        self.assertLessEqual(results["A*"].nodes_explored, results["BFS"].nodes_explored)

    def test_no_path_when_goal_is_walled_off(self) -> None:
        env = MazeEnvironment(rows=5, cols=5, start=(0, 0), goal=(4, 4))
        env.load_walls({(3, 4), (4, 3)})

        for fn in (bfs, dfs, astar):
            res = fn(env)
            self.assertFalse(res.found)
            self.assertEqual(res.path, [])
            self.assertEqual(res.path_length, 0)

    def test_generated_corridor_maze_is_solvable(self) -> None:
        env = MazeEnvironment(rows=15, cols=21)
        env.generate_dfs_maze(seed=42)
        res_bfs = bfs(env)
        res_dfs = dfs(env)
        res_astar = astar(env)

        self.assertTrue(res_bfs.found)
        self.assertTrue(res_dfs.found)
        self.assertTrue(res_astar.found)
        self.assertEqual(res_bfs.path_length, res_astar.path_length)


if __name__ == "__main__":
    unittest.main()
