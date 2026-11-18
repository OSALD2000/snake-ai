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
