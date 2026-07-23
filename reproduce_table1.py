#!/usr/bin/env python3
"""
Reproduce Table 1 (descriptor ablation on SHREC25) and Figure 3 (training
curves) from the manuscript.

Runs with no arguments:

    python reproduce_table1.py

Outputs, written to results/ :
    table1.csv         the reproduced Table 1 (mean +/- std over seeds)
    table1_raw.csv     the same numbers in tidy long form
    figure3.png        the reproduced Figure 3
    runs_summary.csv   per-run final metrics
    runs_history.csv   per-run, per-epoch training curves

The sweep is resumable: re-running after an interruption skips the runs that
are already present in runs_summary.csv.
"""

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import config
from src.logging import SweepLogger

from src.learning.nn import train_best
from shrec25.combinations import load_dataset, build_model, make_config_dict, make_criterion

import warnings
from sklearn.exceptions import UndefinedMetricWarning
warnings.filterwarnings("ignore", category=UndefinedMetricWarning)
warnings.filterwarnings("ignore", message=".*contains classes not in y_true.*")


# Arguments to the script
def parse_args():
    p = argparse.ArgumentParser(
        description="Reproduce Table 1 and Figure 3 from the manuscript.")

    def seed_count(value):
        n = int(value)
        if n < config.N_SEEDS_MINIMUM:
            raise argparse.ArgumentTypeError(
                f"at least {config.N_SEEDS_MINIMUM} seeds are required "
                f"(fewer than that gives a meaningless standard deviation)")
        return n

    p.add_argument("--seeds", type=seed_count, default=config.N_SEEDS_DEFAULT,
                   help=f"seeds per configuration (default: "
                        f"{config.N_SEEDS_DEFAULT}, as reported in the paper; "
                        f"minimum {config.N_SEEDS_MINIMUM})")
    
    return p.parse_args()


# Check whether CUDA is available
def get_device():
    if torch.cuda.is_available():
        print(f"[device] CUDA: {torch.cuda.get_device_name(0)}")
        return torch.device("cuda")
    print(" * No CUDA device found - running on CPU (slower). See the README for options.")
    return torch.device("cpu")


# Manage the different configurations in Table 1
def cells():
    """Every (model, dataset, weighted_loss) cell of Table 1."""
    for model in config.MODELS:
        for dataset in config.DESCRIPTOR_SETS:
            if (model, dataset) in config.UNSUPPORTED:
                continue
            for wl in config.WEIGHTED_LOSS:
                yield model, dataset, wl


def run_sweep(args, device):

    print(f"[config] N_EPOCHS={config.N_EPOCHS}  DESCRIPTOR_DIR={config.DESCRIPTOR_DIR}  RESULTS_DIR={config.RESULTS_DIR}")
    # Set up the logger, to compute statistics when the run is finished
    outdir = Path(config.RESULTS_DIR)
    logger = SweepLogger(outdir)
    done = logger.completed_runs()

    # read labels
    labels_train = np.load(config.DESCRIPTOR_DIR / "labels_train.npy")

    all_cells = list(cells())
    total = len(all_cells) * args.seeds
    print(f"Sweep: {len(all_cells)} configurations x {args.seeds} seeds "
          f"= {total} runs")
    if done:
        print(f"{len(done)} runs already logged; resuming.")

    n_done = 0
    for model, dataset, wl in all_cells:
        key = config.config_key(model, dataset, wl)

        for seed in range(args.seeds):
            n_done += 1
            if (key, seed) in done:
                continue

            print(f"[run {n_done}/{total}] {key} seed {seed}", flush=True)

            # Set seeds
            torch.manual_seed(seed)
            random.seed(seed)
            np.random.seed(seed)

            # translate this configuration
            cfg = make_config_dict(model, dataset, False, wl, False)
            # get the corresponding data loaders
            train_loader, val_loader, test_loader = load_dataset(cfg, seed=seed)


            
            width = train_loader.dataset.__width__()
            n_classes = int(np.unique(np.load(config.DESCRIPTOR_FILES["labels_train"])).size)

            # set up the learning model and send it to whichever device is available
            model_obj = build_model(cfg, width, n_classes).to(device)
            optimiser = torch.optim.Adam(model_obj.parameters(),
                                         lr=config.LEARNING_RATE,
                                         weight_decay=config.WEIGHT_DECAY)
            
            criterion = make_criterion(cfg, labels_train, device)

            run_logger = logger.run(key, model, dataset, wl, seed)
            final = train_best(
                config.N_EPOCHS, model_obj, criterion, optimiser, device,
                train_loader, val_loader,
                save_path=str(outdir / "checkpoint.pth"),
                patience=config.PATIENCE,
                logger=run_logger,
                test_loader=test_loader
            )
            run_logger.finish(**final)

    print("Sweep complete.")


# Compute means and stds to form table 1.

def build_table(outdir):
    import pandas as pd

    df = pd.read_csv(outdir / "runs_summary.csv")
    if df.empty:
        raise SystemExit("runs_summary.csv is empty - nothing to aggregate.")

    records = []
    for metric in ("test_accuracy", "test_f1"):
        g = df.groupby(["dataset", "model", "weighted_loss"])[metric]
        agg = g.agg(["mean", "std", "count"]).reset_index()
        agg["metric"] = metric
        records.append(agg)
    tidy = pd.concat(records, ignore_index=True)
    tidy.to_csv(outdir / "table1_raw.csv", index=False)

    # Wide form, laid out as in the manuscript: rows = descriptor set,
    # columns = (model, loss), one block per metric.
    def cell(row):
        if np.isnan(row["mean"]):
            return "--"
        return f"{row['mean']:.3f} +/- {row['std']:.3f}"

    tidy["cell"] = tidy.apply(cell, axis=1)
    tidy["loss"] = tidy["weighted_loss"].map({1: "Weighted", 0: "Unweighted"})
    tidy["model_label"] = tidy["model"].map(config.MODEL_LABELS)
    tidy["descriptor"] = tidy["dataset"].map(config.DESCRIPTOR_LABELS)

    wide = tidy.pivot_table(index=["metric", "descriptor"],
                            columns=["model_label", "loss"],
                            values="cell", aggfunc="first")

    # order rows and columns as in the paper
    row_order = [config.DESCRIPTOR_LABELS[d] for d in config.DESCRIPTOR_SETS]
    col_order = [(config.MODEL_LABELS[m], l)
                 for m in ["RotationalMLP", "large", "small"]
                 for l in ["Unweighted", "Weighted"]]
    wide = wide.reindex(columns=[c for c in col_order if c in wide.columns])
    wide = wide.reindex([(m, d) for m in ("test_accuracy", "test_f1")
                         for d in row_order if (m, d) in wide.index])
    wide = wide.fillna("--")

    wide.to_csv(outdir / "table1.csv")
    print("\n=== Table 1 ===")
    print(wide.to_string())
    print(f"\nwritten: {outdir / 'table1.csv'}")
    return wide


def build_figure(outdir, min_runs=1):
    """Figure 3: test-accuracy training curves, one per descriptor set.

    Curves pool the two feed-forward models over both loss variants and 
    all seeds; the shaded band is one standard deviation.
    """
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hist = pd.read_csv(outdir / "runs_history.csv")
    hist = hist[hist["model"].isin(["small", "large"])]
    hist = hist.dropna(subset=["test_accuracy"])
    if hist.empty:
        print("[figure] no history rows for models A/B - skipping Figure 3.")
        return

    fig, ax = plt.subplots(figsize=(8, 4.5))
    cmap = plt.get_cmap("tab10")

    for i, dataset in enumerate(config.DESCRIPTOR_SETS):
        sub = hist[hist["dataset"] == dataset]
        if sub.empty:
            continue
        g = sub.groupby("epoch")["test_accuracy"].agg(["mean", "std", "count"])
        # Runs stop at different epochs (early stopping), so the tail of each
        # curve is averaged over progressively fewer runs; truncate it.
        g = g[g["count"] >= min_runs]
        if g.empty:
            continue
        colour = cmap(i % 10)
        ax.plot(g.index, g["mean"], color=colour, lw=1.6,
                label=config.DESCRIPTOR_LABELS[dataset])
        ax.fill_between(g.index, g["mean"] - g["std"], g["mean"] + g["std"],
                        color=colour, alpha=0.18, linewidth=0)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Test accuracy")
    ax.set_title("SHREC25: test accuracy during training, by descriptor set\n"
                 "(mean $\\pm$ std over models A and B, both losses, all seeds)")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()

    out = outdir / "figure3.png"
    fig.savefig(out, dpi=200)
    print(f"written: {out}")


def main():
    args = parse_args()

    outdir = Path(config.RESULTS_DIR)
    # ensure the results directory exists
    outdir.mkdir(parents=True, exist_ok=True)
    
    device = get_device()
    run_sweep(args, device)

    build_table(outdir)
    build_figure(outdir)


if __name__ == "__main__":
    main()