import tempfile
import unittest
from pathlib import Path

import pandas as pd

from qac_gap.reporting.qac_finetune_loss import (
    DEFAULT_SEEDS,
    load_finetune_histories,
    plot_finetune_loss_curves,
)


class QacFinetuneLossPlotTests(unittest.TestCase):
    def test_loads_and_plots_all_five_seed_histories(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for seed in DEFAULT_SEEDS:
                pd.DataFrame(
                    {
                        "epoch": [1, 2, 3],
                        "optimizer_steps_total": [13, 26, 39],
                        "online_train_mae": [1.0, 0.8, 0.6],
                    }
                ).to_csv(root / f"training_history_seed_{seed}.csv", index=False)

            histories = load_finetune_histories(root)
            output = plot_finetune_loss_curves(histories, root / "loss.png", dpi=100)

            self.assertEqual(list(histories), list(DEFAULT_SEEDS))
            self.assertTrue(output.exists())
            self.assertGreater(output.stat().st_size, 0)
            for suffix in (".svg", ".pdf", ".tiff"):
                self.assertTrue(output.with_suffix(suffix).exists())

    def test_rejects_missing_seed_history(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, "seed 42"):
                load_finetune_histories(Path(directory))


if __name__ == "__main__":
    unittest.main()
