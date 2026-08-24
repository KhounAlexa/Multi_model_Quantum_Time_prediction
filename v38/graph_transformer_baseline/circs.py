import os
import pdb
import pickle
import random
import sys

from typing import Callable, List, Optional, Tuple, Any, TYPE_CHECKING

import logging
logger = logging.getLogger("qet-predictor")

if sys.version_info < (3, 10, 0):
    import importlib_resources as resources
else:
    from importlib import resources  # type: ignore[no-redef]

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy
import scipy.signal
import torch
from torchpack.datasets.dataset import Dataset

__all__ = ["CircDataset", "Circ"]


if TYPE_CHECKING:
    from numpy._typing import NDArray


random.seed(1234)



DATASET_PATH = Path(__file__).parent / "dataset" / "training_data_standardization.npy"
DATASET_PATH_PAPER = Path(__file__).parent / "dataset" / "training_data_standardization_paper.npy"

# zone+MLP-aligned train/valid/test membership -- reproduces zone+MLP's per-zone
# train_test_split(random_state=42) and unions the pieces into one global partition
# of the full corpus, indexed by original CSV row number. Lets the graph-transformer
# train/validate/test on the EXACT SAME circuits zone+MLP did, instead of an
# independently-random split -- the two pipelines otherwise split data through
# structurally different processes (per-zone vs global), so matching just the seed
# number would not make the actual circuit membership match.
ALIGNED_SPLIT_PATH = Path(__file__).parent / "dataset" / "aligned_split_indices.pkl"


def load_training_data():
    with open(DATASET_PATH, "rb") as f:
        return pickle.load(f)


def load_training_data_paper():
    with open(DATASET_PATH_PAPER, "rb") as f:
        return pickle.load(f)


def compute_aligned_split_indices(zone_features_cache_path, save_path=ALIGNED_SPLIT_PATH):
    """Run once to build aligned_split_indices.pkl. zone_features_cache_path is
    zone+MLP's cached zone-labeled dataframe (e.g. 7model_4d_dimension/properties/
    features_cache.pkl) -- has one row per circuit, in the same original CSV row
    order as our own training_data_standardization*.npy, with a 'zone' column."""
    import pandas as pd
    from sklearn.model_selection import train_test_split

    df = pd.read_pickle(zone_features_cache_path)
    train_idx, val_idx, test_idx = [], [], []
    for zone in sorted(df["zone"].unique()):
        zone_df = df[df["zone"] == zone]  # no reset_index -- keep original row number
        idx = zone_df.index.to_numpy()
        idx_train, idx_temp = train_test_split(idx, test_size=0.4, random_state=42)
        idx_val, idx_test = train_test_split(idx_temp, test_size=0.5, random_state=42)
        train_idx.extend(idx_train.tolist())
        val_idx.extend(idx_val.tolist())
        test_idx.extend(idx_test.tolist())

    result = {"train": sorted(train_idx), "val": sorted(val_idx), "test": sorted(test_idx)}
    with open(save_path, "wb") as f:
        pickle.dump(result, f)
    print(f"[aligned-split] train={len(result['train'])} val={len(result['val'])} "
          f"test={len(result['test'])} (saved to {save_path})")
    return result


def load_aligned_split_indices():
    with open(ALIGNED_SPLIT_PATH, "rb") as f:
        return pickle.load(f)


def materialize_seed_split(zone_features_cache_path, split_indices, out_dir):
    """Physically writes out the seed-42 aligned split so it's inspectable and
    directly loadable, instead of only existing as row-number indices into
    features_cache.pkl. For each of train/val/test, writes:
      out_dir/<split>/circuit_<row_idx>.qasm  -- the raw QASM text for that circuit
      out_dir/feature_extract_<split>.pkl     -- the features_cache.pkl rows for
                                                  that split only (all columns,
                                                  including 'zone' and 'time_taken')
    <row_idx> is the original features_cache.pkl row number, so every file stays
    traceable back to its source row. split_indices is the dict returned by
    compute_aligned_split_indices()/load_aligned_split_indices() ({"train":[...],
    "val":[...], "test":[...]})."""
    import pandas as pd

    out_dir = Path(out_dir)
    df = pd.read_pickle(zone_features_cache_path)

    for split_name, key in [("train", "train"), ("val", "val"), ("test", "test")]:
        idx = split_indices[key]
        split_df = df.loc[idx]

        circ_dir = out_dir / split_name
        circ_dir.mkdir(parents=True, exist_ok=True)
        for row_idx, row in split_df.iterrows():
            (circ_dir / f"circuit_{row_idx}.qasm").write_text(row["quantum_circuit"])

        split_df.to_pickle(out_dir / f"feature_extract_{split_name}.pkl")
        print(f"[materialize-seed-split] {split_name}: {len(split_df)} circuits "
              f"-> {circ_dir}/ + feature_extract_{split_name}.pkl")


class CircDataset:
    def __init__(self, split_ratio: List[float], shuffle=True):
        super().__init__()
        self.split_ratio = split_ratio
        self.raw = {}
        self.mean = {}
        self.std = {}

        self.shuffle = shuffle

        self._load()
        self._preprocess()
        self._split()

        self.instance_num = len(self.raw["dataset"])
        

    def _load(self):
        self.raw["dataset"] = load_training_data()
        if self.shuffle:
            random.shuffle(self.raw["dataset"])
        # global_features is already (1, N) at save time now -- refine_training_data
        # does the unsqueeze before standardization_training_data runs, so no need to
        # do it again here (would double it to (1, 1, N)).


    def _preprocess(self):
        pass
        

    def _split(self):
        instance_num = len(self.raw["dataset"])
        split_train = self.split_ratio[0]
        split_valid = self.split_ratio[0] + self.split_ratio[1]

        self.raw["train"] = self.raw["dataset"][: int(split_train * instance_num)]
        self.raw["valid"] = self.raw["dataset"][
            int(split_train * instance_num) : int(split_valid * instance_num)
        ]
        self.raw["test"] = self.raw["dataset"][int(split_valid * instance_num) :]
        # self.raw["test"] = self.raw["dataset"][int(split_train * instance_num) :]

    def get_data(self, device, split):
        return [data.to(device) for data in self.raw[split]]

    @property
    def train_data(self):
        return self.raw["train"]

    @property
    def valid_data(self):
        return self.raw["valid"]

    @property
    def test_data(self):
        return self.raw["test"]

    @property
    def gf_dim(self):
        """Actual surviving global-feature count after refine_training_data's
        column drop -- can differ from Simple_Model's length_of_gf default (52),
        so the model must be built using this, not the hardcoded default."""
        return self.raw["dataset"][0].global_features.shape[-1]

    def __getitem__(self, index: int):
        data_this = {"dag": self.raw["dataset"][index]}
        return data_this

    def __len__(self) -> int:
        return self.instance_num


class CircDatasetPaper(CircDataset):
    """Same as CircDataset, but loads the 37-feature (paper's original feature
    set) cached data instead of our 50-feature one. Only _load() differs."""

    def _load(self):
        self.raw["dataset"] = load_training_data_paper()
        if self.shuffle:
            random.shuffle(self.raw["dataset"])


class CircDatasetAligned(CircDataset):
    """Same 50-feature cached data as CircDataset, but train/valid/test membership
    comes from the zone+MLP-aligned index sets (see compute_aligned_split_indices)
    instead of a random shuffle+slice. Must NOT shuffle on load -- position i in the
    cached list has to stay == original CSV row i for the index lookup to be correct."""

    def _load(self):
        self.raw["dataset"] = load_training_data()

    def _split(self):
        indices = load_aligned_split_indices()
        self.raw["train"] = [self.raw["dataset"][i] for i in indices["train"]]
        self.raw["valid"] = [self.raw["dataset"][i] for i in indices["val"]]
        self.raw["test"] = [self.raw["dataset"][i] for i in indices["test"]]


class CircDatasetPaperAligned(CircDatasetPaper):
    """Same 37-feature cached data as CircDatasetPaper, aligned split like
    CircDatasetAligned."""

    def _load(self):
        self.raw["dataset"] = load_training_data_paper()

    def _split(self):
        indices = load_aligned_split_indices()
        self.raw["train"] = [self.raw["dataset"][i] for i in indices["train"]]
        self.raw["valid"] = [self.raw["dataset"][i] for i in indices["val"]]
        self.raw["test"] = [self.raw["dataset"][i] for i in indices["test"]]


class Circ(Dataset):
    def __init__(
        self,
        root: str,
        split_ratio: List[float]
    ):
        self.root = root

        super().__init__(
            {
                split: CircDataset(
                    root=root,
                    split=split,
                    split_ratio=split_ratio,
                )
                for split in ["train", "valid", "test"]
                # for split in ["train", "test"]
            }
        )
