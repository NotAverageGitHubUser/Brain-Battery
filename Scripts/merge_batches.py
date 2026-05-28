"""
merge_batches.py — Merge two preprocessing batches into a single dataset.

Usage:
    python Scripts/merge_batches.py --batch1 Data/batch1 --batch2 Data/batch2 --out Data/merged

Batch2 subject IDs are offset by the number of subjects in batch1.
"""

import argparse
from pathlib import Path

import numpy as np


def merge(batch1_dir: Path, batch2_dir: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    files = ["eeg", "physio", "psd_features", "fatigue_proxy",
             "sqi", "label_workload", "label_stress", "domains", "subjects"]

    b1_subjects = np.load(batch1_dir / "subjects.npy")
    n_subjects_b1 = len(np.unique(b1_subjects))
    print(f"Batch 1: {len(b1_subjects):,} epochs, {n_subjects_b1} subjects (0-{n_subjects_b1-1})")

    b2_subjects = np.load(batch2_dir / "subjects.npy")
    n_subjects_b2 = len(np.unique(b2_subjects))
    print(f"Batch 2: {len(b2_subjects):,} epochs, {n_subjects_b2} subjects (will be {n_subjects_b1}-{n_subjects_b1+n_subjects_b2-1})")

    for name in files:
        p1 = batch1_dir / f"{name}.npy"
        p2 = batch2_dir / f"{name}.npy"

        if not p1.exists() or not p2.exists():
            print(f"  [SKIP] {name}.npy missing in one batch")
            continue

        a1 = np.load(p1)
        a2 = np.load(p2)

        if name == "subjects":
            a2 = (a2.astype(np.int16) + n_subjects_b1).astype(a1.dtype)

        merged = np.concatenate([a1, a2], axis=0)
        np.save(out_dir / f"{name}.npy", merged)
        print(f"  {name}.npy: {a1.shape} + {a2.shape} -> {merged.shape}")

    total = np.load(out_dir / "subjects.npy")
    n_total = len(np.unique(total))
    print(f"\nMerged: {len(total):,} epochs, {n_total} subjects (0-{total.max()})")
    print(f"Output: {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch1", type=str, required=True)
    parser.add_argument("--batch2", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()
    merge(Path(args.batch1), Path(args.batch2), Path(args.out))
