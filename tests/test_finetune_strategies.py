import unittest

import torch

from qac_gap.training.gnn_finetune_onqac import (
    DEFAULT_PRESET,
    FINETUNE_PRESETS,
    configure_trainable_layers,
    create_model_from_checkpoint,
    resolve_finetune_options,
)
from qac_gap.model.gap_gnn import GapPredictionGNN


class FinetuneStrategyTests(unittest.TestCase):
    def make_model(self, num_edge_features=1):
        return GapPredictionGNN(
            num_node_features=9,
            gat_dims=[16, 16],
            mlp_dims=[16, 16],
            num_edge_features=num_edge_features,
            num_global_features=3,
            num_heads=2,
            dropout=0.1,
        )

    def test_presets_cover_all_freeze_strategies_with_and_without_augmentation(self):
        combinations = {
            (
                values["freeze_strategy"],
                values["coord_noise_std"] > 0,
                values["node_mask_ratio"] > 0,
            )
            for values in FINETUNE_PRESETS.values()
        }
        self.assertEqual(
            combinations,
            {
                ("A", False, False),
                ("A", True, True),
                ("B", False, False),
                ("B", True, True),
                ("C", False, False),
                ("C", True, True),
            },
        )
        self.assertEqual(DEFAULT_PRESET, "last_gat_plus_head_augmented")

    def test_baseline_matches_original_full_finetuning_without_augmentation(self):
        options = resolve_finetune_options("baseline")
        self.assertEqual(options["freeze_strategy"], "A")
        self.assertEqual(options["coord_noise_std"], 0.0)
        self.assertEqual(options["node_mask_ratio"], 0.0)

    def test_augmentation_controls_can_be_overridden_independently(self):
        options = resolve_finetune_options(
            "last_gat_plus_head",
            coord_noise_std=0.02,
            node_mask_ratio=0.0,
        )
        self.assertEqual(options["freeze_strategy"], "C")
        self.assertEqual(options["coord_noise_std"], 0.02)
        self.assertEqual(options["node_mask_ratio"], 0.0)

    def test_strategy_a_trains_every_parameter(self):
        model = self.make_model()
        stats = configure_trainable_layers(model, "A")
        self.assertEqual(stats["trainable_params"], stats["total_params"])
        self.assertTrue(all(parameter.requires_grad for parameter in model.parameters()))

    def test_strategy_b_trains_only_mlp_head(self):
        model = self.make_model()
        configure_trainable_layers(model, "B")
        self.assertTrue(all(not p.requires_grad for p in model.gat_layers.parameters()))
        self.assertTrue(all(p.requires_grad for p in model.mlp_layers.parameters()))
        self.assertTrue(all(p.requires_grad for p in model.output_layer.parameters()))

    def test_strategy_c_trains_last_gat_and_mlp_head(self):
        model = self.make_model()
        configure_trainable_layers(model, "C")
        self.assertTrue(all(not p.requires_grad for p in model.gat_layers[0].parameters()))
        self.assertTrue(all(p.requires_grad for p in model.gat_layers[-1].parameters()))
        self.assertTrue(all(p.requires_grad for p in model.mlp_layers.parameters()))

    def test_checkpoint_reconstruction_uses_recorded_edge_dimension(self):
        original = self.make_model(num_edge_features=2)
        checkpoint = {
            "model_config": {
                "gat_dims": [16, 16],
                "mlp_dims": [16, 16],
                "num_heads": 2,
                "dropout": 0.1,
            },
            "dataset_info": {
                "num_node_features": 9,
                "num_edge_features": 2,
                "num_global_features": 3,
            },
            "model_state_dict": original.state_dict(),
        }
        restored = create_model_from_checkpoint(checkpoint, torch.device("cpu"))
        self.assertEqual(restored.num_edge_features, 2)


if __name__ == "__main__":
    unittest.main()
