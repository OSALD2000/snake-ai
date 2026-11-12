import unittest

from snake_ai.game import SnakeGame


class GameBoundaryTests(unittest.TestCase):

    def test_last_apple_fills_board(self):
        game = SnakeGame(size=4)
        game.body = [(2, 0)] + [(x, y) for y in range(4) for x in range(4)
                                 if (x, y) not in {(2, 0), (3, 0)}]
        game.food = (3, 0)
        state, reward, done = game.step(0)
        self.assertEqual((len(game.body), game.score, reward, done), (16, 1, 10.0, True))
        self.assertIsNone(game.food)
        self.assertEqual(state[-4:], (0.0,) * 4)

    def test_non_tail_body_collision(self):
        game = SnakeGame(size=4)
        game.body = [(1, 1), (2, 1), (2, 2), (1, 2)]
        game.food = (0, 0)
        before = game.body[:]
        self.assertEqual(game.state()[0], 1.0)
        _, reward, done = game.step(0)
        self.assertEqual((reward, done, game.body), (-10.0, True, before))

    def test_reset_after_collision(self):
        game = SnakeGame(size=4)
        game.step(0)
        game.step(0)
        self.assertTrue(game.done)
        state = game.reset()
        self.assertEqual((game.body, game.direction, game.score, game.done),
                         ([(2, 2), (1, 2)], 1, 0, False))
        self.assertEqual(state, game.state())
        self.assertNotIn(game.food, game.body)
