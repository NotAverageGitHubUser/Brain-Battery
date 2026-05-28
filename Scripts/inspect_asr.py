"""
inspect_asr.py — Compare ASR vs non-ASR preprocessed data quality.

Outputs results/asr_quality_report.json and a formatted table to stdout.
Uses subjects 12-23 from non-ASR data to match the ASR subjects (UN_113-UN_124).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import welch

ROOT = Path(__file__).resolve().parent.parent
SFREQ = 256.0


def load_arrays(data_dir: Path) -> dict:
    arrays = {}
    for name in ["eeg", "physio", "psd_features", "sqi",
                  "label_workload", "subjects", "domains"]:
        p = data_dir / f"{name}.npy"
        if p.exists():
            arrays[name] = np.load(p)
        else:
            print(f"  [WARN] {p} not found")
    return arrays


def compute_snr(eeg: np.ndarray, sfreq: float = 256.0) -> np.ndarray:
    n_epochs = eeg.shape[0]
    nperseg = min(eeg.shape[2], 512)
    freqs, psd = welch(eeg, fs=sfreq, nperseg=nperseg,
                       noverlap=nperseg // 2, axis=2)
    sig_mask = (freqs >= 0.5) & (freqs < 40.0)
    noise_mask = (freqs >= 100.0) & (freqs < 125.0)
    if not np.any(noise_mask):
        noise_mask = (freqs >= 80.0) & (freqs < 100.0)
    sig_power = np.mean(psd[:, :, sig_mask], axis=-1) + 1e-30
    noise_power = np.mean(psd[:, :, noise_mask], axis=-1) + 1e-30
    return 10.0 * np.log10(sig_power / noise_power)


def instance_normalize_eeg(eeg: np.ndarray) -> np.ndarray:
    mean = eeg.mean(axis=(1, 2), keepdims=True)
    std = eeg.std(axis=(1, 2), keepdims=True) + 1e-8
    return np.clip((eeg - mean) / std, -5.0, 5.0)


def analyze(noasr_dir: Path, asr_dir: Path, subject_offset: int = 12):
    print(f"Loading non-ASR data from {noasr_dir}...")
    noasr = load_arrays(noasr_dir)
    print(f"Loading ASR data from {asr_dir}...")
    asr = load_arrays(asr_dir)

    noasr_mask = noasr["subjects"] >= subject_offset
    n_noasr = int(noasr_mask.sum())
    n_asr = len(asr["eeg"])

    report = {"comparison": "ASR vs non-ASR (matched subjects UN_113-UN_124)", "datasets": {}}

    print(f"\n{'='*75}")
    print(f"DATA QUALITY COMPARISON: ASR vs Non-ASR (matched subjects)")
    print(f"{'='*75}")

    # --- Epoch counts ---
    print(f"\n{'Metric':<40s} {'Non-ASR':>15s} {'ASR':>15s}")
    print("-" * 70)
    print(f"{'Total epochs':<40s} {n_noasr:>15,} {n_asr:>15,}")
    print(f"{'Epoch ratio (ASR / non-ASR)':<40s} {'':>15s} {n_asr/n_noasr*100:>14.1f}%")

    # --- Per-subject epoch counts ---
    print(f"\n{'Per-subject epoch counts:'}")
    print(f"  {'Subject':<10s} {'(UN_xxx)':<10s} {'Non-ASR':>10s} {'ASR':>10s} {'Ratio':>10s}")
    subj_report = {}
    for asr_s in range(12):
        noasr_s = asr_s + subject_offset
        n_orig = int((noasr["subjects"] == noasr_s).sum())
        n_clean = int((asr["subjects"] == asr_s).sum())
        ratio = n_clean / n_orig * 100 if n_orig > 0 else 0
        un_id = f"UN_{noasr_s + 101}"
        print(f"  S{asr_s:02d}       {un_id:<10s} {n_orig:>10,} {n_clean:>10,} {ratio:>9.1f}%")
        subj_report[str(asr_s)] = {"un_id": un_id, "noasr_epochs": n_orig,
                                    "asr_epochs": n_clean, "ratio_pct": round(ratio, 1)}

    # --- EEG amplitude stats ---
    noasr_eeg = noasr["eeg"][noasr_mask]
    asr_eeg = asr["eeg"]

    print(f"\n{'EEG Signal Statistics:'}")
    for name, arr in [("Non-ASR", noasr_eeg), ("ASR", asr_eeg)]:
        print(f"  {name}:")
        print(f"    min={arr.min():.4e} V  max={arr.max():.4e} V")
        print(f"    mean={arr.mean():.4e} V  std={arr.std():.4e} V")
        epoch_stds = arr.std(axis=(1, 2))
        print(f"    per-epoch std: median={np.median(epoch_stds):.4e} V  "
              f"p5={np.percentile(epoch_stds, 5):.4e}  p95={np.percentile(epoch_stds, 95):.4e}")

    # --- Amplitude distribution ---
    print(f"\n{'Amplitude distribution (fraction of epochs below threshold):'}")
    print(f"  {'Threshold':<20s} {'Non-ASR':>15s} {'ASR':>15s}")
    noasr_maxabs = np.max(np.abs(noasr_eeg), axis=(1, 2))
    asr_maxabs = np.max(np.abs(asr_eeg), axis=(1, 2))
    amp_report = {}
    for thr_uv in [1, 5, 10, 50, 100]:
        thr_v = thr_uv * 1e-6
        noasr_frac = (noasr_maxabs < thr_v).mean()
        asr_frac = (asr_maxabs < thr_v).mean()
        print(f"  <{thr_uv:3d} uV           {noasr_frac:>14.1%} {asr_frac:>14.1%}")
        amp_report[f"below_{thr_uv}uV"] = {"noasr": round(float(noasr_frac), 4),
                                             "asr": round(float(asr_frac), 4)}

    # --- SNR (computed from raw PSD, not SQI file) ---
    print(f"\n{'Computing SNR from PSD (sampling 5000 epochs each)...'}")
    rng = np.random.default_rng(42)
    n_sample = min(5000, len(noasr_eeg), len(asr_eeg))
    idx_noasr = rng.choice(len(noasr_eeg), n_sample, replace=False)
    idx_asr = rng.choice(len(asr_eeg), n_sample, replace=False)

    snr_noasr = compute_snr(noasr_eeg[idx_noasr])
    snr_asr = compute_snr(asr_eeg[idx_asr])

    print(f"  {'Channel':<10s} {'Non-ASR SNR (dB)':>18s} {'ASR SNR (dB)':>18s}")
    channels = ["TP9", "AF7", "AF8", "TP10"]
    snr_report = {}
    for i, ch in enumerate(channels):
        m_noasr = snr_noasr[:, i].mean()
        m_asr = snr_asr[:, i].mean()
        print(f"  {ch:<10s} {m_noasr:>18.2f} {m_asr:>18.2f}")
        snr_report[ch] = {"noasr_dB": round(float(m_noasr), 2),
                          "asr_dB": round(float(m_asr), 2)}

    # --- CRITICAL: Instance-normalized comparison ---
    print(f"\n{'CRITICAL CHECK: Instance-normalized EEG (what the model sees):'}")
    noasr_normed = instance_normalize_eeg(noasr_eeg[idx_noasr])
    asr_normed = instance_normalize_eeg(asr_eeg[idx_asr])

    for name, arr in [("Non-ASR normed", noasr_normed), ("ASR normed", asr_normed)]:
        print(f"  {name}:")
        print(f"    mean={arr.mean():.4f}  std={arr.std():.4f}")
        print(f"    min={arr.min():.4f}  max={arr.max():.4f}")
        epoch_vars = arr.var(axis=(1, 2))
        print(f"    per-epoch variance: median={np.median(epoch_vars):.4f}  "
              f"p5={np.percentile(epoch_vars, 5):.4f}  p95={np.percentile(epoch_vars, 95):.4f}")
        clipped_frac = ((arr == 5.0) | (arr == -5.0)).mean()
        print(f"    fraction at clip boundary (+-5): {clipped_frac:.4%}")

    # --- Check if instance norm on ASR data produces degenerate distributions ---
    noasr_snr_normed = compute_snr(noasr_normed)
    asr_snr_normed = compute_snr(asr_normed)
    print(f"\n  {'Post-instance-norm SNR (dB):'}")
    print(f"  {'Channel':<10s} {'Non-ASR':>18s} {'ASR':>18s}")
    norm_snr_report = {}
    for i, ch in enumerate(channels):
        m_noasr = noasr_snr_normed[:, i].mean()
        m_asr = asr_snr_normed[:, i].mean()
        print(f"  {ch:<10s} {m_noasr:>18.2f} {m_asr:>18.2f}")
        norm_snr_report[ch] = {"noasr_dB": round(float(m_noasr), 2),
                                "asr_dB": round(float(m_asr), 2)}

    # --- PSD features comparison ---
    noasr_psd = noasr["psd_features"][noasr_mask]
    asr_psd = asr["psd_features"]
    print(f"\n{'PSD Feature Comparison:'}")
    print(f"  {'Stat':<15s} {'Non-ASR':>15s} {'ASR':>15s}")
    print(f"  {'NaN count':<15s} {np.isnan(noasr_psd).sum():>15,} {np.isnan(asr_psd).sum():>15,}")
    print(f"  {'Inf count':<15s} {np.isinf(noasr_psd).sum():>15,} {np.isinf(asr_psd).sum():>15,}")
    print(f"  {'Min':<15s} {noasr_psd.min():>15.3f} {asr_psd.min():>15.3f}")
    print(f"  {'Max':<15s} {noasr_psd.max():>15.3f} {asr_psd.max():>15.3f}")
    print(f"  {'Mean':<15s} {noasr_psd.mean():>15.3f} {asr_psd.mean():>15.3f}")
    print(f"  {'Std':<15s} {noasr_psd.std():>15.3f} {asr_psd.std():>15.3f}")

    # --- Label balance ---
    noasr_labels = noasr["label_workload"][noasr_mask]
    asr_labels = asr["label_workload"]
    print(f"\n{'Label Balance:'}")
    print(f"  {'Label':<15s} {'Non-ASR':>15s} {'ASR':>15s}")
    for v, name in [(-1, "Ambiguous"), (0, "Low CW"), (1, "High CW")]:
        n1 = int((noasr_labels == v).sum())
        n2 = int((asr_labels == v).sum())
        print(f"  {name:<15s} {n1:>15,} {n2:>15,}")

    # Valid label balance
    noasr_valid = noasr_labels[noasr_labels != -1]
    asr_valid = asr_labels[asr_labels != -1]
    noasr_pct = (noasr_valid == 1).mean() * 100
    asr_pct = (asr_valid == 1).mean() * 100
    print(f"  {'High CW %':<15s} {noasr_pct:>14.1f}% {asr_pct:>14.1f}%")

    # --- Verdict ---
    asr_std = asr_eeg.std()
    noasr_std = noasr_eeg.std()
    std_ratio = noasr_std / asr_std
    asr_mean_snr = np.mean([snr_asr[:, i].mean() for i in range(4)])
    noasr_mean_snr = np.mean([snr_noasr[:, i].mean() for i in range(4)])

    print(f"\n{'='*75}")
    print("VERDICT")
    print(f"{'='*75}")
    print(f"  EEG amplitude collapse: {std_ratio:.1f}x (non-ASR std / ASR std)")
    print(f"  Raw SNR drop: {noasr_mean_snr:.1f} dB -> {asr_mean_snr:.1f} dB")

    asr_norm_mean_snr = np.mean([asr_snr_normed[:, i].mean() for i in range(4)])
    noasr_norm_mean_snr = np.mean([noasr_snr_normed[:, i].mean() for i in range(4)])
    print(f"  Post-instance-norm SNR: non-ASR={noasr_norm_mean_snr:.1f} dB, ASR={asr_norm_mean_snr:.1f} dB")

    if asr_norm_mean_snr > 1.0:
        print("  -> Instance norm PARTIALLY rescues signal. Eval may show moderate performance.")
    elif asr_mean_snr < 1.0:
        print("  -> Signal likely destroyed. Expect near-chance classification.")
    else:
        print("  -> Marginal signal. Eval results will be definitive.")

    # --- Save report ---
    report["datasets"] = {
        "noasr": {"dir": str(noasr_dir), "epochs": n_noasr, "subjects": "12-23 (UN_113-UN_124)"},
        "asr": {"dir": str(asr_dir), "epochs": n_asr, "subjects": "0-11 (UN_113-UN_124)"},
    }
    report["per_subject"] = subj_report
    report["amplitude_distribution"] = amp_report
    report["raw_snr_dB"] = snr_report
    report["instance_norm_snr_dB"] = norm_snr_report
    report["eeg_stats"] = {
        "noasr_std_V": round(float(noasr_std), 8),
        "asr_std_V": round(float(asr_std), 8),
        "collapse_ratio": round(float(std_ratio), 1),
    }
    report["psd"] = {
        "noasr_range": [round(float(noasr_psd.min()), 3), round(float(noasr_psd.max()), 3)],
        "asr_range": [round(float(asr_psd.min()), 3), round(float(asr_psd.max()), 3)],
    }

    out_path = ROOT / "results" / "asr_quality_report.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nReport saved to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare ASR vs non-ASR data quality")
    parser.add_argument("--noasr", type=str, default=str(ROOT / "Data"))
    parser.add_argument("--asr", type=str, default=str(ROOT / "Data" / "universe_processed_asr"))
    parser.add_argument("--subject-offset", type=int, default=12,
                        help="Non-ASR subject ID offset for matching (default: 12)")
    args = parser.parse_args()
    analyze(Path(args.noasr), Path(args.asr), args.subject_offset)
