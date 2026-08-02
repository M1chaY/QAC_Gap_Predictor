"""Deterministic DataLoader construction shared by training workflows."""

import torch
from torch_geometric.loader import DataLoader


def make_seeded_train_loader(data, batch_size: int, seed: int) -> DataLoader:
    """Build a shuffled loader isolated from model and global RNG consumption."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        data,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )
