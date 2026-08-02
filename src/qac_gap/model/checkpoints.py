"""Checkpoint loading and model reconstruction for all training stages."""

from pathlib import Path

import torch

from qac_gap.model.gap_gnn import GapPredictionGNN


def create_model_from_checkpoint(
    checkpoint: dict,
    device: torch.device,
) -> GapPredictionGNN:
    """Rebuild the exact model schema recorded in a checkpoint."""
    model_config = checkpoint["model_config"]
    dataset_info = checkpoint["dataset_info"]
    model = GapPredictionGNN(
        num_node_features=dataset_info["num_node_features"],
        gat_dims=model_config["gat_dims"],
        mlp_dims=model_config["mlp_dims"],
        num_edge_features=dataset_info.get("num_edge_features", 1),
        num_global_features=dataset_info["num_global_features"],
        num_heads=model_config["num_heads"],
        dropout=model_config["dropout"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device)


def load_checkpoint(path: Path, device: torch.device) -> dict:
    """Load a trusted project checkpoint with an explicit target device."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {path}")
    return torch.load(path, map_location=device, weights_only=False)


def load_pretrained_checkpoint(path: Path, device: torch.device) -> dict:
    """Load the QM9 pretraining checkpoint and report its validation snapshot."""
    print(f"Loading pretrained model: {path}")
    checkpoint = load_checkpoint(path, device)
    print(f"  Best epoch: {checkpoint['epoch']}")
    print(f"  Val MAE: {checkpoint['val_mae']:.4f}")
    return checkpoint


def load_finetuned_model(
    path: Path,
    device: torch.device,
) -> tuple[GapPredictionGNN, dict]:
    """Load a finetuned checkpoint and return an evaluation-mode model."""
    checkpoint = load_checkpoint(path, device)
    model = create_model_from_checkpoint(checkpoint, device)
    model.eval()
    return model, checkpoint
