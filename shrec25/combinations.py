"""
Dataset assembly, model construction and loss setup for the SHREC25
experiments.

This module defines functions only: importing it has no side effects and
touches no files.  All paths come from src.config; none are written as
literals here.

The experiment driver is reproduce_table1.py.
"""

import numpy as np
import torch
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader

from functools import lru_cache

from src import config
from src.learning.nn import SimpleNN, SimpleNNLarger
from src.learning.geometric_models import RotationalMLP
from src.learning.data_loaders import (
    AugmentationDataSet,
    SphericalSectorsPermutation,
    DodecahedralPermutation,
)

# ---------------------------------------------------------------------------
# Descriptor configurations
#
# Each descriptor set is defined by three properties rather than by a separate
# branch of code:
#
#   sector      which sector partition to use, if any
#   strip_topo  keep only the first six features per sector, discarding the
#               sublevelset topological features ("no-topo" configurations)
#   alpha       whether to append the global Alpha persistence descriptors
# ---------------------------------------------------------------------------
DATASET_SPEC = {
    "alpha":            {"sector": None,  "strip_topo": False, "alpha": True},
    "no_top_spherical": {"sector": "sph", "strip_topo": True,  "alpha": False},
    "no_top_dodeca":    {"sector": "dod", "strip_topo": True,  "alpha": False},
    "spherical":        {"sector": "sph", "strip_topo": False, "alpha": False},
    "dodeca":           {"sector": "dod", "strip_topo": False, "alpha": False},
    "alpha_spherical":  {"sector": "sph", "strip_topo": False, "alpha": True},
    "alpha_dodeca":     {"sector": "dod", "strip_topo": False, "alpha": True},
}

N_BLOCKS = {"sph": 8, "dod": 12}
PERMUTATION = {"sph": SphericalSectorsPermutation, "dod": DodecahedralPermutation}

N_GEOMETRIC_FEATURES = 6      # features per sector that are not topological


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def load_descriptors():
    """Load the precomputed descriptor matrices.

    The spherical matrices are stored already subsampled to one row per
    protein; no further subsampling is applied here.
    """
    f = config.DESCRIPTOR_FILES
    data = {
        "alpha_train": np.load(f["alpha_train"]),
        "alpha_test":  np.load(f["alpha_test"]),
        "sph_train":   np.load(f["spherical_train"]),
        "sph_test":    np.load(f["spherical_test"]),
        "dod_train":   np.load(f["dodeca_train"]),
        "dod_test":    np.load(f["dodeca_test"]),
    }
    labels_train = np.load(f["labels_train"])
    labels_test = np.load(f["labels_test"])

    n_train, n_test = len(labels_train), len(labels_test)
    for name, arr in data.items():
        expected = n_train if name.endswith("_train") else n_test
        if arr.shape[0] != expected:
            raise ValueError(
                f"{name} has {arr.shape[0]} rows but there are {expected} "
                f"labels. The descriptor matrices and the labels must be "
                f"aligned row by row.")

    return data, labels_train, labels_test


def reduce_labels(labels_train, labels_test, coverage=config.COVERAGE):
    """Merge the smallest classes into a single collective class.

    Classes are ranked by size and the largest are retained until their
    cumulative membership first reaches `coverage` of the training set; the
    remainder are merged.  The criterion is computed on the training
    distribution and applied to both splits.
    """
    uniq, counts = np.unique(labels_train, return_counts=True)
    order = np.argsort(-counts)
    uniq_sorted, counts_sorted = uniq[order], counts[order]

    cum = np.cumsum(counts_sorted) / float(counts_sorted.sum())
    keep_count = int(np.searchsorted(cum, coverage) + 1)

    kept = sorted(int(c) for c in uniq_sorted[:keep_count])
    dumped = set(int(c) for c in uniq_sorted[keep_count:])
    collective = keep_count
    index_of = {c: i for i, c in enumerate(kept)}

    def transform(arr):
        return np.array([collective if int(x) in dumped else index_of[int(x)]
                         for x in arr])

    return transform(labels_train), transform(labels_test)


def _strip_topology(arr, n_blocks):
    """Keep only the geometric/electrostatic features within each sector."""
    n = arr.shape[0]
    return arr.reshape(n, n_blocks, -1)[:, :, :N_GEOMETRIC_FEATURES].reshape(n, -1)


def make_config_dict(model_size, dataset, augmentation, weighted_loss,
                     reduced, rotate_test=False):
    return {
        "model_size": model_size,
        "dataset": dataset,
        "augmentation": augmentation,
        "weighted_loss": weighted_loss,
        "reduced": reduced,
        "rotate_test": rotate_test,
    }


def config_hash(cfg):
    return (f"{cfg['model_size']}__{cfg['dataset']}"
            f"__aug{int(cfg['augmentation'])}"
            f"__Weights{int(cfg['weighted_loss'])}"
            f"__reduced{int(cfg['reduced'])}")



def load_dataset(cfg, seed):
    """Build the train, validation and test loaders for one configuration.

    `seed` fixes the stratified train/validation split, so that a given seed
    reproduces exactly rather than only in distribution.
    """

    spec = DATASET_SPEC[cfg["dataset"]]
    data, labels_train, labels_test = load_descriptors()

    if cfg["reduced"]:
        labels_train, labels_test = reduce_labels(labels_train, labels_test)

    # -- stratified train/validation split ---------------------------------
    splitter = StratifiedShuffleSplit(
        n_splits=1, train_size=config.TRAIN_FRACTION, random_state=seed)
    train_idx, val_idx = next(
        splitter.split(np.zeros(len(labels_train)), labels_train))

    # -- sector descriptors ------------------------------------------------
    sector = spec["sector"]
    if sector is None:
        sec_train = sec_val = sec_test = None
        transform = None
    else:
        n_blocks = N_BLOCKS[sector]
        train_full = data[f"{sector}_train"]
        test_full = data[f"{sector}_test"]

        if spec["strip_topo"]:
            train_full = _strip_topology(train_full, n_blocks)
            test_full = _strip_topology(test_full, n_blocks)

        sec_train = train_full[train_idx]
        sec_val = train_full[val_idx]
        sec_test = test_full

        block_size = sec_train.shape[1] // n_blocks
        transform = PERMUTATION[sector](Block_Size=block_size).transform

    # -- Alpha descriptors -------------------------------------------------
    if spec["alpha"]:
        alpha_train = data["alpha_train"][train_idx]
        alpha_val = data["alpha_train"][val_idx]
        alpha_test = data["alpha_test"]
    else:
        alpha_train = alpha_val = alpha_test = None

    # -- datasets ----------------------------------------------------------
    train_aug = transform if cfg["augmentation"] else None
    test_aug = transform if cfg.get("rotate_test") else None

    train_set = AugmentationDataSet(sec_train, alpha_train,
                                    labels_train[train_idx],
                                    augmentation=train_aug)
    val_set = AugmentationDataSet(sec_val, alpha_val,
                                  labels_train[val_idx],
                                  augmentation=None)
    test_set = AugmentationDataSet(sec_test, alpha_test, labels_test,
                                   augmentation=test_aug)

    train_loader = DataLoader(train_set, batch_size=config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=config.BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=len(labels_test), shuffle=False)

    

    return train_loader, val_loader, test_loader


# ---------------------------------------------------------------------------
# Model and loss
# ---------------------------------------------------------------------------

def build_model(cfg, input_width, n_classes):
    """Instantiate the model for one configuration.

    The permutation-invariant model partitions its input into sector blocks
    and therefore cannot be used with the Alpha-only descriptors.
    """
    name = cfg["model_size"]
    if name == "small":
        return SimpleNN(input_width, n_classes)
    if name == "large":
        return SimpleNNLarger(input_width, n_classes)
    if name == "RotationalMLP":
        spec = DATASET_SPEC[cfg["dataset"]]
        if spec["sector"] is None:
            raise ValueError(
                "RotationalMLP requires sector-structured descriptors and "
                "cannot be used with the Alpha-only configuration.")
        n_blocks = N_BLOCKS[spec["sector"]]
        block_size = (N_GEOMETRIC_FEATURES if spec["strip_topo"]
                      else 2 * N_GEOMETRIC_FEATURES)
        return RotationalMLP(input_width, n_classes, n_blocks, block_size)
    raise ValueError(f"Unknown model: {name}")


def make_criterion(cfg, labels_train, device):
    """Cross-entropy, optionally with square-root-tempered class weights.

    Balanced weights are raised to the power 0.5, which moderates the
    reweighting of the smallest classes; this is the setting reported in the
    manuscript.
    """
    if not cfg["weighted_loss"]:
        return torch.nn.CrossEntropyLoss()

    weights = compute_class_weight("balanced",
                                   classes=np.unique(labels_train),
                                   y=labels_train)
    weights = torch.tensor(weights ** 0.5, dtype=torch.float32).to(device)
    return torch.nn.CrossEntropyLoss(weight=weights)