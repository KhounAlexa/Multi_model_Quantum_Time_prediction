import torch
import torch.nn as nn
import torch.optim

from torchpack.utils.config import configs
from torchpack.utils.typing import Optimizer, Scheduler

from circs import CircDataset, CircDatasetPaper, CircDatasetAligned, CircDatasetPaperAligned
from transformer import Simple_Model


__all__ = [
    "make_dataset",
    "make_dataset_paper",
    "make_dataset_aligned",
    "make_dataset_paper_aligned",
    "make_model",
    "make_criterion",
    "make_optimizer",
    "make_scheduler",
]


# ---------------------------------------------------------
# Dataset
# ---------------------------------------------------------
def make_dataset():
    """
    Load the graph dataset and split into
    train / validation / test.
    """
    dataset = CircDataset(configs.dataset.split_ratio)
    return dataset


def make_dataset_paper():
    """Same as make_dataset(), but loads the 37-feature (paper's original
    feature set) cached dataset via CircDatasetPaper instead."""
    dataset = CircDatasetPaper(configs.dataset.split_ratio)
    return dataset


def make_dataset_aligned():
    """Same 50-feature data as make_dataset(), but train/valid/test membership
    matches zone+MLP's collective per-zone split (see circs.py::CircDatasetAligned)
    instead of an independently-random one."""
    dataset = CircDatasetAligned(configs.dataset.split_ratio)
    return dataset


def make_dataset_paper_aligned():
    """Same 37-feature data as make_dataset_paper(), aligned split like
    make_dataset_aligned()."""
    dataset = CircDatasetPaperAligned(configs.dataset.split_ratio)
    return dataset


# ---------------------------------------------------------
# Model
# ---------------------------------------------------------
def make_model(gf_dim: int = None) -> nn.Module:
    """
    Create the Transformer GNN model.

    gf_dim: actual surviving global-feature count (dataset.gf_dim) --
    refine_training_data drops always-zero columns, so this can differ
    from Simple_Model's length_of_gf default (52). Pass it explicitly
    once the dataset is loaded, rather than relying on the default.
    """
    if gf_dim is not None:
        model = Simple_Model(configs.model, length_of_gf=gf_dim)
    else:
        model = Simple_Model(configs.model)
    return model


# ---------------------------------------------------------
# Loss
# ---------------------------------------------------------
def make_criterion() -> nn.Module:
    """
    Regression loss.
    """
    if configs.criterion.name.lower() == "mse":
        return nn.MSELoss()

    raise NotImplementedError(
        f"Unknown criterion: {configs.criterion.name}"
    )


# ---------------------------------------------------------
# Optimizer
# ---------------------------------------------------------
def make_optimizer(model: nn.Module) -> Optimizer:

    if configs.optimizer.name.lower() == "adam":
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=configs.optimizer.lr,
            weight_decay=configs.optimizer.weight_decay,
        )

    elif configs.optimizer.name.lower() == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=configs.optimizer.lr,
            momentum=configs.optimizer.momentum,
            weight_decay=configs.optimizer.weight_decay,
        )

    else:
        raise NotImplementedError(
            f"Unknown optimizer: {configs.optimizer.name}"
        )

    return optimizer


# ---------------------------------------------------------
# Learning-rate Scheduler
# ---------------------------------------------------------
def make_scheduler(optimizer: Optimizer) -> Scheduler:

    if configs.scheduler.name.lower() == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=configs.num_epochs,
            eta_min=0,
        )

    elif configs.scheduler.name.lower() == "constant":
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda epoch: 1.0,
        )

    else:
        raise NotImplementedError(
            f"Unknown scheduler: {configs.scheduler.name}"
        )

    return scheduler