# logging.py
"""
Local run logging. We had used wandb originally, but this must work without the reviewer
having to configure anything, so we must switch to a local log.

Two CSV files are written incrementally into the output directory:

runs_summary.csv   one row per training run: config, seed, final metrics.
                   This is what Table 1 is aggregated from.

runs_history.csv   one row per (run, evaluated epoch): the training curves.
                    This is what Figure 3 is aggregated from.

Both are appended as the run proceeds. 
"""

import csv
import os
from pathlib import Path

SUMMARY_FIELDS = [
    "run_key", "model", "dataset", "weighted_loss", "seed",
    "test_accuracy", "test_f1", "test_bal_accuracy",
    "val_accuracy", "val_f1", "final_epoch",
]

HISTORY_FIELDS = [
    "run_key", "model", "dataset", "weighted_loss", "seed",
    "epoch", "train_loss", "val_loss",
    "val_accuracy", "val_f1",
    "test_accuracy", "test_f1", "test_bal_accuracy",
]


def _ensure_header(path, fields):
    """Create the file with a header row if it does not exist yet."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with open(path, "w", newline="") as fh:
            csv.DictWriter(fh, fieldnames=fields).writeheader()


class SweepLogger:
    """Owns the two CSV files for a whole sweep."""

    def __init__(self, outdir):
        self.outdir = Path(outdir)
        self.summary_path = self.outdir / "runs_summary.csv"
        self.history_path = self.outdir / "runs_history.csv"
        _ensure_header(self.summary_path, SUMMARY_FIELDS)
        _ensure_header(self.history_path, HISTORY_FIELDS)

    # -- resume support ----------------------------------------------------
    def completed_runs(self):
        """Set of (run_key, seed) already present in runs_summary.csv."""
        done = set()
        if not self.summary_path.exists():
            return done
        with open(self.summary_path, newline="") as fh:
            for row in csv.DictReader(fh):
                try:
                    done.add((row["run_key"], int(row["seed"])))
                except (KeyError, ValueError):
                    continue          # tolerate a truncated final line
        return done

    def run(self, run_key, model, dataset, weighted_loss, seed):
        """Return a RunLogger for a single training run."""
        return RunLogger(self, run_key, model, dataset, weighted_loss, seed)

    # -- internal ----------------------------------------------------------
    def _append(self, path, fields, row):
        with open(path, "a", newline="") as fh:
            csv.DictWriter(fh, fieldnames=fields).writerow(row)
            fh.flush()
            os.fsync(fh.fileno())     # survive an abrupt kill mid-sweep


class RunLogger:
    """Per-run handle passed into the training loop."""

    def __init__(self, sweep, run_key, model, dataset, weighted_loss, seed):
        self.sweep = sweep
        self.ident = {
            "run_key": run_key,
            "model": model,
            "dataset": dataset,
            "weighted_loss": int(bool(weighted_loss)),
            "seed": seed,
        }
        self.last_epoch = -1

    def log_epoch(self, epoch, **metrics):
        """Called from the training loop at every evaluated epoch."""
        row = dict(self.ident)
        row["epoch"] = epoch
        for field in HISTORY_FIELDS:
            if field not in row:
                row[field] = metrics.get(field, "")
        self.last_epoch = epoch
        self.sweep._append(self.sweep.history_path, HISTORY_FIELDS, row)

    def finish(self, **final_metrics):
        """Called once, after training, with the final-epoch metrics."""
        row = dict(self.ident)
        row["final_epoch"] = self.last_epoch
        for field in SUMMARY_FIELDS:
            if field not in row:
                row[field] = final_metrics.get(field, "")
        self.sweep._append(self.sweep.summary_path, SUMMARY_FIELDS, row)