from __future__ import annotations
from typing import Optional, Tuple

import torch
from torch.utils.data import DataLoader


def make_train_val_loaders(dataset, training_params, seed: int = 0) -> Tuple[DataLoader, Optional[DataLoader]]:
    """Create train and optional validation DataLoaders from a dataset.

    Parameters
    - dataset: a torch.utils.data.Dataset
    - training_params: instance with attributes `batch_size`, `val_split`, `val_batch_size`, `shuffle`
    - seed: random seed for reproducible split

    Returns (train_loader, val_loader) where val_loader may be None if no validation.
    """
    val_split = float(getattr(training_params, "val_split", 0.0))
    batch_size = int(getattr(training_params, "batch_size", 128))
    val_batch = getattr(training_params, "val_batch_size", None)

    if val_split > 0.0:
        val_size = int(len(dataset) * val_split)
        train_size = len(dataset) - val_size
        generator = torch.Generator()
        generator.manual_seed(int(seed))
        train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size], generator=generator)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        vbs = int(val_batch) if val_batch is not None else batch_size
        val_loader = DataLoader(val_ds, batch_size=vbs, shuffle=False)
        return train_loader, val_loader

    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    return train_loader, None
