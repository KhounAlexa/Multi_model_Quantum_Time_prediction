import random
import sys
sys.path.append('../model')
import builder
from trainer import trainer
import os
from pathlib import Path
import numpy as np
import torch
import torch.backends.cudnn
from torch_geometric.loader import DataLoader
from torchpack.utils.config import configs
from torchpack.utils.logging import logger


def training() -> None:
    seed = 1234
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True

    configs.load(str(Path(__file__).parent / "config.yaml"), recursive=True)
    print(f"[1] Loaded config.yaml -> dataset.split_ratio={configs.dataset.split_ratio}, batch_size={configs.batch_size}, epochs={configs.num_epochs}")
    
    if configs.device == "gpu":
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"[2] Using device: {device}")

    if isinstance(configs.optimizer.lr, str):
        configs.optimizer.lr = eval(configs.optimizer.lr)

    dataset = builder.make_dataset()
    print(f"[3] Loaded dataset -> train={len(dataset.train_data)}, valid={len(dataset.valid_data)}, test={len(dataset.test_data)} (total {len(dataset)})")
    print(f"[3b] Actual global-feature dim after refine_training_data: {dataset.gf_dim}")

    model = builder.make_model(gf_dim=dataset.gf_dim)
    model.to(device)
    print(f"[4] Built model: {model.__class__.__name__}, {sum(p.numel() for p in model.parameters())} params")
    logger.info(f"Model Size: {sum(p.numel() for p in model.parameters())}")
    dataflow = {
        split: DataLoader(dataset.get_data(device, split), batch_size=configs.batch_size)
        for split in ["train", "valid", "test"]
    }
    for split, loader in dataflow.items():
        print(f"[5] {split} DataLoader: {len(loader.dataset)} graphs -> {len(loader)} batches of size {configs.batch_size}")

    criterion = builder.make_criterion()
    optimizer = builder.make_optimizer(model)
    scheduler = builder.make_scheduler(optimizer)
    print(f"[6] criterion={criterion.__class__.__name__}, optimizer={optimizer.__class__.__name__}(lr={configs.optimizer.lr}), scheduler={scheduler.__class__.__name__}")
    my_trainer = trainer(
        model=model, device=device, criterion=criterion,
        optimizer=optimizer, scheduler=scheduler, loaders=dataflow, configs=configs,
    )
    print(f"[7] Trainer ready -> checkpoints will save to {my_trainer.checkpoint_path}")

    print(f"[8] Starting training loop ({configs.num_epochs} epochs)...")
    my_trainer.train()
    print("[9] Training done. Running test set...")
    my_trainer.test()
    print("[10] Saving all results...")
    my_trainer.saveall()
    print(f"[11] Done. Results saved to {my_trainer.parameter_path / 'all_results.pth'}")

def training_paper() -> None:
    """Same as training(), but uses the paper's 37-feature dataset
    (make_dataset_paper) and saves checkpoints under a separate
    parameter_name ("paper_features") so it never touches the 50-feature
    run's checkpoint/results."""
    seed = 1234
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True

    configs.load(str(Path(__file__).parent / "config.yaml"), recursive=True)
    configs.parameter_name = "paper_features"
    print(f"[1] Loaded config.yaml -> parameter_name={configs.parameter_name}, dataset.split_ratio={configs.dataset.split_ratio}, batch_size={configs.batch_size}, epochs={configs.num_epochs}")

    if configs.device == "gpu":
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"[2] Using device: {device}")

    if isinstance(configs.optimizer.lr, str):
        configs.optimizer.lr = eval(configs.optimizer.lr)

    dataset = builder.make_dataset_paper()
    print(f"[3] Loaded dataset (paper features) -> train={len(dataset.train_data)}, valid={len(dataset.valid_data)}, test={len(dataset.test_data)} (total {len(dataset)})")
    print(f"[3b] Actual global-feature dim after refine_training_data: {dataset.gf_dim}")

    model = builder.make_model(gf_dim=dataset.gf_dim)
    model.to(device)
    print(f"[4] Built model: {model.__class__.__name__}, {sum(p.numel() for p in model.parameters())} params")
    logger.info(f"Model Size: {sum(p.numel() for p in model.parameters())}")
    dataflow = {
        split: DataLoader(dataset.get_data(device, split), batch_size=configs.batch_size)
        for split in ["train", "valid", "test"]
    }
    for split, loader in dataflow.items():
        print(f"[5] {split} DataLoader: {len(loader.dataset)} graphs -> {len(loader)} batches of size {configs.batch_size}")

    criterion = builder.make_criterion()
    optimizer = builder.make_optimizer(model)
    scheduler = builder.make_scheduler(optimizer)
    print(f"[6] criterion={criterion.__class__.__name__}, optimizer={optimizer.__class__.__name__}(lr={configs.optimizer.lr}), scheduler={scheduler.__class__.__name__}")
    my_trainer = trainer(
        model=model, device=device, criterion=criterion,
        optimizer=optimizer, scheduler=scheduler, loaders=dataflow, configs=configs,
    )
    print(f"[7] Trainer ready -> checkpoints will save to {my_trainer.checkpoint_path}")

    print(f"[8] Starting training loop ({configs.num_epochs} epochs)...")
    my_trainer.train()
    print("[9] Training done. Running test set...")
    my_trainer.test()
    print("[10] Saving all results...")
    my_trainer.saveall()
    print(f"[11] Done. Results saved to {my_trainer.parameter_path / 'all_results.pth'}")


def training_aligned() -> None:
    """Same as training(), but uses the zone+MLP-aligned split (make_dataset_aligned)
    instead of an independently-random one -- train/valid/test membership matches
    what zone+MLP collectively used, so the two models see the exact same circuits.
    Saves checkpoints under parameter_name "full_features_aligned". Seed matches
    zone+MLP's (42) too, not just the data split."""
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True

    configs.load(str(Path(__file__).parent / "config.yaml"), recursive=True)
    configs.parameter_name = "full_features_aligned"
    print(f"[1] Loaded config.yaml -> parameter_name={configs.parameter_name}, dataset.split_ratio={configs.dataset.split_ratio}, batch_size={configs.batch_size}, epochs={configs.num_epochs}")

    if configs.device == "gpu":
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"[2] Using device: {device}")

    if isinstance(configs.optimizer.lr, str):
        configs.optimizer.lr = eval(configs.optimizer.lr)

    dataset = builder.make_dataset_aligned()
    print(f"[3] Loaded dataset (zone+MLP-aligned split) -> train={len(dataset.train_data)}, valid={len(dataset.valid_data)}, test={len(dataset.test_data)} (total {len(dataset)})")
    print(f"[3b] Actual global-feature dim after refine_training_data: {dataset.gf_dim}")

    model = builder.make_model(gf_dim=dataset.gf_dim)
    model.to(device)
    print(f"[4] Built model: {model.__class__.__name__}, {sum(p.numel() for p in model.parameters())} params")
    logger.info(f"Model Size: {sum(p.numel() for p in model.parameters())}")
    dataflow = {
        split: DataLoader(dataset.get_data(device, split), batch_size=configs.batch_size)
        for split in ["train", "valid", "test"]
    }
    for split, loader in dataflow.items():
        print(f"[5] {split} DataLoader: {len(loader.dataset)} graphs -> {len(loader)} batches of size {configs.batch_size}")

    criterion = builder.make_criterion()
    optimizer = builder.make_optimizer(model)
    scheduler = builder.make_scheduler(optimizer)
    print(f"[6] criterion={criterion.__class__.__name__}, optimizer={optimizer.__class__.__name__}(lr={configs.optimizer.lr}), scheduler={scheduler.__class__.__name__}")
    my_trainer = trainer(
        model=model, device=device, criterion=criterion,
        optimizer=optimizer, scheduler=scheduler, loaders=dataflow, configs=configs,
    )
    print(f"[7] Trainer ready -> checkpoints will save to {my_trainer.checkpoint_path}")

    print(f"[8] Starting training loop ({configs.num_epochs} epochs)...")
    my_trainer.train()
    print("[9] Training done. Running test set...")
    my_trainer.test()
    print("[10] Saving all results...")
    my_trainer.saveall()
    print(f"[11] Done. Results saved to {my_trainer.parameter_path / 'all_results.pth'}")


def training_paper_aligned() -> None:
    """Same as training_paper(), but uses the zone+MLP-aligned split
    (make_dataset_paper_aligned) instead of an independently-random one.
    Saves checkpoints under parameter_name "paper_features_aligned". Seed
    matches zone+MLP's (42) too, not just the data split."""
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True

    configs.load(str(Path(__file__).parent / "config.yaml"), recursive=True)
    configs.parameter_name = "paper_features_aligned"
    print(f"[1] Loaded config.yaml -> parameter_name={configs.parameter_name}, dataset.split_ratio={configs.dataset.split_ratio}, batch_size={configs.batch_size}, epochs={configs.num_epochs}")

    if configs.device == "gpu":
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"[2] Using device: {device}")

    if isinstance(configs.optimizer.lr, str):
        configs.optimizer.lr = eval(configs.optimizer.lr)

    dataset = builder.make_dataset_paper_aligned()
    print(f"[3] Loaded dataset (paper features, zone+MLP-aligned split) -> train={len(dataset.train_data)}, valid={len(dataset.valid_data)}, test={len(dataset.test_data)} (total {len(dataset)})")
    print(f"[3b] Actual global-feature dim after refine_training_data: {dataset.gf_dim}")

    model = builder.make_model(gf_dim=dataset.gf_dim)
    model.to(device)
    print(f"[4] Built model: {model.__class__.__name__}, {sum(p.numel() for p in model.parameters())} params")
    logger.info(f"Model Size: {sum(p.numel() for p in model.parameters())}")
    dataflow = {
        split: DataLoader(dataset.get_data(device, split), batch_size=configs.batch_size)
        for split in ["train", "valid", "test"]
    }
    for split, loader in dataflow.items():
        print(f"[5] {split} DataLoader: {len(loader.dataset)} graphs -> {len(loader)} batches of size {configs.batch_size}")

    criterion = builder.make_criterion()
    optimizer = builder.make_optimizer(model)
    scheduler = builder.make_scheduler(optimizer)
    print(f"[6] criterion={criterion.__class__.__name__}, optimizer={optimizer.__class__.__name__}(lr={configs.optimizer.lr}), scheduler={scheduler.__class__.__name__}")
    my_trainer = trainer(
        model=model, device=device, criterion=criterion,
        optimizer=optimizer, scheduler=scheduler, loaders=dataflow, configs=configs,
    )
    print(f"[7] Trainer ready -> checkpoints will save to {my_trainer.checkpoint_path}")

    print(f"[8] Starting training loop ({configs.num_epochs} epochs)...")
    my_trainer.train()
    print("[9] Training done. Running test set...")
    my_trainer.test()
    print("[10] Saving all results...")
    my_trainer.saveall()
    print(f"[11] Done. Results saved to {my_trainer.parameter_path / 'all_results.pth'}")


def training_paper_aligned_batch32() -> None:
    """Same as training_paper_aligned(), but with batch_size overridden to 32
    (config.yaml default is 16) -- a batch-size sensitivity check on the same
    seed-42 aligned split. Saves under a separate parameter_name so it never
    touches the batch_size=16 run's checkpoint/results."""
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True

    configs.load(str(Path(__file__).parent / "config.yaml"), recursive=True)
    configs.parameter_name = "paper_features_aligned_batch32"
    configs.batch_size = 32
    print(f"[1] Loaded config.yaml -> parameter_name={configs.parameter_name}, dataset.split_ratio={configs.dataset.split_ratio}, batch_size={configs.batch_size}, epochs={configs.num_epochs}")

    if configs.device == "gpu":
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"[2] Using device: {device}")

    if isinstance(configs.optimizer.lr, str):
        configs.optimizer.lr = eval(configs.optimizer.lr)

    dataset = builder.make_dataset_paper_aligned()
    print(f"[3] Loaded dataset (paper features, zone+MLP-aligned split) -> train={len(dataset.train_data)}, valid={len(dataset.valid_data)}, test={len(dataset.test_data)} (total {len(dataset)})")
    print(f"[3b] Actual global-feature dim after refine_training_data: {dataset.gf_dim}")

    model = builder.make_model(gf_dim=dataset.gf_dim)
    model.to(device)
    print(f"[4] Built model: {model.__class__.__name__}, {sum(p.numel() for p in model.parameters())} params")
    logger.info(f"Model Size: {sum(p.numel() for p in model.parameters())}")
    dataflow = {
        split: DataLoader(dataset.get_data(device, split), batch_size=configs.batch_size)
        for split in ["train", "valid", "test"]
    }
    for split, loader in dataflow.items():
        print(f"[5] {split} DataLoader: {len(loader.dataset)} graphs -> {len(loader)} batches of size {configs.batch_size}")

    criterion = builder.make_criterion()
    optimizer = builder.make_optimizer(model)
    scheduler = builder.make_scheduler(optimizer)
    print(f"[6] criterion={criterion.__class__.__name__}, optimizer={optimizer.__class__.__name__}(lr={configs.optimizer.lr}), scheduler={scheduler.__class__.__name__}")
    my_trainer = trainer(
        model=model, device=device, criterion=criterion,
        optimizer=optimizer, scheduler=scheduler, loaders=dataflow, configs=configs,
    )
    print(f"[7] Trainer ready -> checkpoints will save to {my_trainer.checkpoint_path}")

    print(f"[8] Starting training loop ({configs.num_epochs} epochs)...")
    my_trainer.train()
    print("[9] Training done. Running test set...")
    my_trainer.test()
    print("[10] Saving all results...")
    my_trainer.saveall()
    print(f"[11] Done. Results saved to {my_trainer.parameter_path / 'all_results.pth'}")

def training_paper_aligned_batch64(seed=42) -> None:
    """Same as training_paper_aligned(), but with batch_size overridden to 64
    (config.yaml default is 16) -- a batch-size sensitivity check on the same
    seed-42 aligned split. Saves under a separate parameter_name so it never
    touches the batch_size=16 run's checkpoint/results. patience overridden to
    50 (config.yaml default is 100) to match zone+MLP's get_zone_config patience
    for large zones. seed param controls weight-init only (torch/np/random) --
    the aligned split itself is always the same fixed file regardless of seed."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True

    configs.load(str(Path(__file__).parent / "config.yaml"), recursive=True)
    configs.parameter_name = "paper_features_aligned_batch64" if seed == 42 else f"paper_features_aligned_batch64_seed{seed}"
    configs.batch_size = 64
    configs.patience = 50
    print(f"[1] Loaded config.yaml -> parameter_name={configs.parameter_name}, dataset.split_ratio={configs.dataset.split_ratio}, batch_size={configs.batch_size}, patience={configs.patience}, epochs={configs.num_epochs}")

    if configs.device == "gpu":
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"[2] Using device: {device}")

    if isinstance(configs.optimizer.lr, str):
        configs.optimizer.lr = eval(configs.optimizer.lr)

    dataset = builder.make_dataset_paper_aligned()
    print(f"[3] Loaded dataset (paper features, zone+MLP-aligned split) -> train={len(dataset.train_data)}, valid={len(dataset.valid_data)}, test={len(dataset.test_data)} (total {len(dataset)})")
    print(f"[3b] Actual global-feature dim after refine_training_data: {dataset.gf_dim}")

    model = builder.make_model(gf_dim=dataset.gf_dim)
    model.to(device)
    print(f"[4] Built model: {model.__class__.__name__}, {sum(p.numel() for p in model.parameters())} params")
    logger.info(f"Model Size: {sum(p.numel() for p in model.parameters())}")
    dataflow = {
        split: DataLoader(dataset.get_data(device, split), batch_size=configs.batch_size)
        for split in ["train", "valid", "test"]
    }
    for split, loader in dataflow.items():
        print(f"[5] {split} DataLoader: {len(loader.dataset)} graphs -> {len(loader)} batches of size {configs.batch_size}")

    criterion = builder.make_criterion()
    optimizer = builder.make_optimizer(model)
    scheduler = builder.make_scheduler(optimizer)
    print(f"[6] criterion={criterion.__class__.__name__}, optimizer={optimizer.__class__.__name__}(lr={configs.optimizer.lr}), scheduler={scheduler.__class__.__name__}")
    my_trainer = trainer(
        model=model, device=device, criterion=criterion,
        optimizer=optimizer, scheduler=scheduler, loaders=dataflow, configs=configs,
    )
    print(f"[7] Trainer ready -> checkpoints will save to {my_trainer.checkpoint_path}")

    print(f"[8] Starting training loop ({configs.num_epochs} epochs)...")
    my_trainer.train()
    print("[9] Training done. Running test set...")
    my_trainer.test()
    print("[10] Saving all results...")
    my_trainer.saveall()
    print(f"[11] Done. Results saved to {my_trainer.parameter_path / 'all_results.pth'}")


if __name__ == "__main__":
    training()

