import json
import tempfile
import unittest
from pathlib import Path

from snake_ai.agent import QNetwork


class ModelContractTests(unittest.TestCase):

    def test_load_rejects_mismatched_hidden_biases(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            QNetwork().save(path)
            weights = json.loads(path.read_text(encoding="utf-8"))
            weights["first_bias"].pop()
            path.write_text(json.dumps(weights), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "dimensions"):
                QNetwork.load(path)

    def test_load_preserves_nondefault_hidden_width(self):
        network = QNetwork(seed=8, hidden_size=3)
        state = (1.0,) * 11
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            network.save(path)
            restored = QNetwork.load(path)
        self.assertEqual(len(restored.first), 3)
        self.assertEqual(restored.values(state), network.values(state))

    def test_nonterminal_target_includes_next_value(self):
        network = QNetwork()
        network.second_bias = [0.0, 0.0, 4.0]
        state = (0.0,) * 11
        network.learn(state, 0, 1.0, state, done=False, rate=0.1, discount=0.5)
        self.assertAlmostEqual(network.values(state)[0], 0.3)

    def test_large_terminal_reward_clips_error(self):
        network = QNetwork()
        state = (0.0,) * 11
        network.learn(state, 0, 1000.0, state, done=True, rate=0.1)
        self.assertEqual(network.values(state)[0], 1.0)
