import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from snake_ai.agent import QNetwork
from snake_ai.train import main, run_game


class TrainingCliTests(unittest.TestCase):

    def test_training_saves_a_loadable_model(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "small.json"
            args = ["train", "--episodes", "2", "--eval-games", "2", "--model", str(model)]
            output = io.StringIO()
            with patch("sys.argv", args), redirect_stdout(output):
                main()
            self.assertEqual(len(QNetwork.load(model).values((0.0,) * 11)), 3)
            self.assertIn("Trained agent:", output.getvalue())
            self.assertIn("Random actions:", output.getvalue())

    def test_cli_rejects_zero_training_episodes(self):
        error = io.StringIO()
        with patch("sys.argv", ["train", "--episodes", "0"]), redirect_stderr(error):
            with self.assertRaises(SystemExit) as failure:
                main()
        self.assertEqual(failure.exception.code, 2)
        self.assertIn("must be positive", error.getvalue())

    def test_move_cap_marks_final_learning_update_terminal(self):
        agent = QNetwork()
        with patch.object(agent, "act", return_value=0), patch.object(agent, "learn") as learn:
            run_game(agent, seed=5, learn=True, max_steps=2)
        self.assertEqual([call.args[-1] for call in learn.call_args_list], [False, True])

    def test_evaluation_does_not_update_weights(self):
        agent = QNetwork(seed=7)
        with patch.object(agent, "learn", wraps=agent.learn) as learn:
            run_game(agent, seed=12)
        learn.assert_not_called()
