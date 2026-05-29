"""
record_muse.py -- Record raw EEG from Muse headband to disk.

Records continuous 4-channel EEG (TP9, AF7, AF8, TP10) at 256 Hz with a
session label. Output is one .npy file (channels x samples, float32, Volts)
plus a sidecar .json with session metadata.

Recordings can be replayed after the Muse is gone, or used for personalization
analysis, demo footage, or further training.

Connection methods:
  1. brainflow  (preferred, no extra app) -- requires Muse 2 or Muse S
  2. pylsl      (fallback)                 -- requires BlueMuse running

Usage:
    python Scripts/record_muse.py --label baseline_eyes_closed --duration 120
    python Scripts/record_muse.py --label high_workload_nback  --duration 300
    python Scripts/record_muse.py --label working_real         --duration 600

Files written to recordings/<timestamp>_<label>/
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np

SFREQ = 256.0
CHANNELS = ["TP9", "AF7", "AF8", "TP10"]


def record_brainflow(duration: float, board_id: Optional[int] = None) -> np.ndarray:
    """Record from Muse via brainflow direct BLE connection."""
    try:
        from brainflow.board_shim import BoardShim, BrainFlowInputParams, BoardIds
    except ImportError:
        sys.exit("brainflow not installed. Run: pip install brainflow")

    if board_id is None:
        board_id = BoardIds.MUSE_S_BOARD.value
    params = BrainFlowInputParams()

    BoardShim.enable_dev_board_logger()
    board = BoardShim(board_id, params)
    print("Connecting to Muse via brainflow (BLE)...")
    try:
        board.prepare_session()
    except Exception as e:
        sys.exit(f"Failed to prepare brainflow session: {e}\n"
                 "  - Turn on Muse and hold button until LED blinks\n"
                 "  - Move within 1-2m of laptop\n"
                 "  - Close other apps using Muse (MindMonitor, Petal, etc)")

    board.start_stream()
    print(f"Recording {duration}s... (Ctrl+C to stop early)")

    start = time.time()
    try:
        while time.time() - start < duration:
            elapsed = time.time() - start
            remaining = duration - elapsed
            print(f"\r  Elapsed: {elapsed:5.1f}s  /  Remaining: {remaining:5.1f}s",
                  end="", flush=True)
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nStopped by user.")

    print("\nFetching buffered samples...")
    data = board.get_board_data()
    board.stop_stream()
    board.release_session()

    eeg_channels = BoardShim.get_eeg_channels(board_id)[:4]
    eeg = data[eeg_channels].astype(np.float32) * 1e-6
    print(f"Captured {eeg.shape[1]} samples ({eeg.shape[1] / SFREQ:.1f}s) on 4 channels")
    return eeg


def record_pylsl(duration: float) -> np.ndarray:
    """Record from Muse via pylsl (BlueMuse running)."""
    try:
        import pylsl
    except ImportError:
        sys.exit("pylsl not installed. Run: pip install pylsl")

    print("Searching for Muse LSL stream (BlueMuse must be running)...")
    streams = pylsl.resolve_byprop("type", "EEG", timeout=5.0)
    if not streams:
        sys.exit("No EEG stream found. Open BlueMuse -> Start Streaming first.")

    inlet = pylsl.StreamInlet(streams[0])
    n_samples = int(duration * SFREQ)
    buf = np.zeros((4, n_samples), dtype=np.float32)

    print(f"Recording {duration}s...")
    start = time.time()
    i = 0
    try:
        while i < n_samples:
            sample, _ = inlet.pull_sample(timeout=1.0)
            if sample:
                buf[:, i] = np.array(sample[:4], dtype=np.float32) * 1e-6
                i += 1
            if i % int(SFREQ) == 0 and i > 0:
                elapsed = time.time() - start
                print(f"\r  Captured: {i / SFREQ:5.1f}s real  /  Elapsed: {elapsed:5.1f}s",
                      end="", flush=True)
    except KeyboardInterrupt:
        print("\nStopped by user.")

    print()
    return buf[:, :i]


def main():
    parser = argparse.ArgumentParser(description="Record raw EEG from Muse headband")
    parser.add_argument("--label", required=True,
                        help="Session label (e.g., baseline_eyes_closed, high_workload_nback)")
    parser.add_argument("--duration", type=float, default=120,
                        help="Recording duration in seconds (default: 120)")
    parser.add_argument("--method", choices=["brainflow", "pylsl", "auto"],
                        default="auto", help="Connection method (default: auto)")
    parser.add_argument("--notes", default="", help="Free-text notes for this session")
    parser.add_argument("--output-dir", default="recordings",
                        help="Output directory (default: recordings/)")
    args = parser.parse_args()

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.output_dir) / f"{ts}_{args.label}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Session: {args.label}")
    print(f"Duration: {args.duration}s")
    print(f"Output: {out_dir}")
    print()

    if args.method == "auto":
        try:
            import brainflow  # noqa
            method = "brainflow"
        except ImportError:
            method = "pylsl"
        print(f"Auto-selected method: {method}")
    else:
        method = args.method

    if method == "brainflow":
        eeg = record_brainflow(args.duration)
    else:
        eeg = record_pylsl(args.duration)

    eeg_path = out_dir / "eeg.npy"
    meta_path = out_dir / "session.json"
    np.save(eeg_path, eeg)

    meta = {
        "label": args.label,
        "notes": args.notes,
        "timestamp_utc": ts,
        "duration_s": float(eeg.shape[1] / SFREQ),
        "n_samples": int(eeg.shape[1]),
        "sfreq": SFREQ,
        "channels": CHANNELS,
        "units": "Volts (float32)",
        "method": method,
        "eeg_file": "eeg.npy",
        "shape": list(eeg.shape),
        "amplitude_uV": {
            "min": float(eeg.min() * 1e6),
            "max": float(eeg.max() * 1e6),
            "std_per_channel": [float(eeg[c].std() * 1e6) for c in range(4)],
        },
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nSaved:")
    print(f"  {eeg_path}  ({eeg.nbytes / 1024 / 1024:.1f} MB)")
    print(f"  {meta_path}")
    print(f"\nQuality check:")
    print(f"  Min:  {eeg.min() * 1e6:.1f} uV  (should be in -200..+200 range)")
    print(f"  Max:  {eeg.max() * 1e6:.1f} uV")
    print(f"  Std per channel (uV):")
    for ch, name in zip(range(4), CHANNELS):
        print(f"    {name:5s}: {eeg[ch].std() * 1e6:6.2f}")
    print("\nHealthy std is typically 5-30 uV. Lower means flat/disconnected channel.")


if __name__ == "__main__":
    main()
