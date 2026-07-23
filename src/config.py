# Config.py
"""
Here we define every configuration: paths, parameters, etc.

"""

import os
from pathlib import Path

# Set all paths relative to the repository root

REPO_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = REPO_ROOT / "data"

# standard paths
DESCRIPTOR_DIR = DATA_DIR / "descriptors" # these are precomputed
RAW_DIR = DATA_DIR / "raw"  # these DO NOT exist unless the user downloads them
RESULTS_DIR  = REPO_ROOT / "results"

# the tests/ script sets path overrides as env variables. If they are not set, keep the standard ones
DESCRIPTOR_DIR = Path(os.environ.get("PSC_DESCRIPTOR_DIR", DATA_DIR / "descriptors"))
RESULTS_DIR    = Path(os.environ.get("PSC_RESULTS_DIR",    REPO_ROOT / "results"))


# Sublevelset filtration threshold.

THRESHOLD_TAG = "tenth"
THRESHOLD_LAMBDA = 1.0 / 10

# Precomputed descriptor matrices

DESCRIPTOR_FILES = {
    "alpha_train":      DESCRIPTOR_DIR / "alpha_train.npy",
    "alpha_test":       DESCRIPTOR_DIR / "alpha_test.npy",
    "spherical_train":  DESCRIPTOR_DIR / f"spherical_{THRESHOLD_TAG}_train.npy",
    "spherical_test":   DESCRIPTOR_DIR / f"spherical_{THRESHOLD_TAG}_test.npy",
    "dodeca_train":     DESCRIPTOR_DIR / f"dodecahedral_{THRESHOLD_TAG}_train.npy",
    "dodeca_test":      DESCRIPTOR_DIR / f"dodecahedral_{THRESHOLD_TAG}_test.npy",
    "labels_train":     DESCRIPTOR_DIR / "labels_train.npy",
    "labels_test":      DESCRIPTOR_DIR / "labels_test.npy",
}

# Configuration sweep for Table 1:
#   - full (unreduced) 97-class dataset
#   - no augmentation, on training nor test
#   - weighted and unweighted cross-entropy
DESCRIPTOR_SETS = [
    "alpha",
    "no_top_spherical",
    "no_top_dodeca",
    "spherical",
    "dodeca",
    "alpha_spherical",
    "alpha_dodeca",
]

MODELS = ["small", "large", "RotationalMLP"]

# Model C cannot be run on the Alpha-only descriptors, which have no sector structure.
# We introduce this hack to exclude this configuration from running. These cells are  
# reported as "--" in the table.
UNSUPPORTED = {("RotationalMLP", "alpha")}

WEIGHTED_LOSS = [True, False]

COVERAGE = 0.95

# Names corresponding to the paper
MODEL_LABELS = {
    "small": "A (Smaller)",
    "large": "B (Larger)",
    "RotationalMLP": "C (RotationalMLP)",
}
DESCRIPTOR_LABELS = {
    "alpha": "Alpha",
    "no_top_spherical": "Spherical (no topo)",
    "no_top_dodeca": "Dodecahedral (no topo)",
    "spherical": "Spherical",
    "dodeca": "Dodecahedral",
    "alpha_spherical": "Alpha + Spherical",
    "alpha_dodeca": "Alpha + Dodecahedral",
}


# Training hyperparameters

N_EPOCHS = 250
# Override if tests/ is run, otherwise keep standard
N_EPOCHS       = int(os.environ.get("PSC_N_EPOCHS", 250))
PATIENCE = 15                
LEARNING_RATE = 4e-4          
WEIGHT_DECAY = 1e-4         
BATCH_SIZE = 128              
TRAIN_FRACTION = 0.8      

N_SEEDS_DEFAULT = 10         
N_SEEDS_MINIMUM = 3  # below at least this, the averages are meaningless


def config_key(model, dataset, weighted_loss):
    """Canonical identifier for one Table 1 cell."""
    wl = 1 if weighted_loss else 0
    return f"{model}__{dataset}__aug0__Weights{wl}__reduced0"

