> LLM Wiki — Brain Battery Dashboard Last updated: 2026-04-16

---

## Cognitive Workload (Hero Metric)

**What it measures:** Mental effort required by a task. **What it is NOT:** Emotional stress (different labels, different biomarkers).

```python
# Raw model output
P(high CW) = softmax( workload_head( EEG ⊕ Physio ⊕ Freq ) )₁

# Hero metric (v4.2+)  ← reversed from v4.1 bandwidth
Workload = 100 × P(high CW)
# 0%  = fully rested
# 100% = brain maxed out
```

**Colour scale (v4.2+):**

|Range|Color|Label|Hex|
|---|---|---|---|
|0–30%|Green|LOW EFFORT|`#00CC77`|
|30–70%|Amber|ACTIVE|`#E09000`|
|70–100%|Red|HEAVY LOAD|`#E05050`|

**Threshold (Demo mode):** Fixed at 0.5 → Workload threshold = 50%. **Threshold (Live mode):** Personalized via Welford algorithm (see below).

**Previous version note:** v4.1 used `Bandwidth = 100×(1−P)` where high = good. v4.2 reversed this to `Workload = 100×P` where high = bad. The variable `bw_hist` was globally renamed to `wl_hist` and `mean_bw` → `mean_wl`.

Source: [[raw/Lawhern_2018_EEGNet.pdf]] · [[raw/Holm_2009_beta_ratio.pdf]]

---

## Mental Fatigue (Spectral — No Model)

```python
# Klimesch (1999) theta/alpha ratio
Fatigue = log(θ_power) − log(α_power)

# Band definitions:
θ = 4–8 Hz   (drowsy, slow)
α = 8–13 Hz  (alert, relaxed)

# Scaled to 0–100 for display:
fatigue_scaled = clip((theta_log - alpha_log + 1.5) × 40, 0, 100)
```

Rising fatigue ≠ high workload. They can move independently. Computed from raw EEG PSD per epoch — the model is not involved.

Source: [[raw/Klimesch_1999.pdf]]

---

## EMA Smoothing

```python
# Applied to both workload and fatigue every inference tick
display[t] = α × model_output[t] + (1 − α) × display[t−1]

# α = 0.7 (default): reacts within ~3 frames (~6 seconds)
# α = 1.0: instant, noisy
# α = 0.1: very smooth, slow to react
```

Source: Standard exponential moving average (no citation required)

---

## Personalized Workload (Live Mode)

```python
def personalized_workload(cw_prob: float, profile: dict) -> float:
    """
    Map raw P(high CW) to 0–100 using user's personal CW range.
    High output = high workload = bad.
    """
    lo, hi = profile["range_min"], profile["range_max"]
    return round(clip((cw_prob - lo) / max(hi - lo, 0.05), 0, 1) * 100.0, 1)
```

**Threshold:**

```python
def personalized_threshold(profile: dict) -> float:
    """threshold = μ + 0.5σ, clamped [0.30, 0.80]"""
    return clip(profile["mean"] + 0.5 × personalized_std(profile), 0.30, 0.80)
```

Source: [[raw/Welford_1962.pdf]]

---

## Welford Online Mean/Variance

```python
# Numerically stable running statistics — no catastrophic cancellation
def update_profile(profile: dict, cw_prob: float) -> dict:
    profile["count"] += 1
    delta = cw_prob - profile["mean"]
    profile["mean"] += delta / profile["count"]
    profile["M2"]   += delta * (cw_prob - profile["mean"])
    # ...range tracking with slow EMA (α=0.02)
    return profile
```

Source: [[raw/Welford_1962.pdf]]

---

## Signal Quality Index (SQI)

```python
# Live mode — per-channel std heuristic after instance normalisation
def is_signal_stable(eeg_epoch: np.ndarray) -> Tuple[bool, str]:
    ch_std = eeg_epoch.std(axis=1)
    if any(ch_std < 0.01): return False, "Flat signal"    # disconnected
    if any(ch_std > 3.0):  return False, "Movement artefact"
    return True, "OK"
```

**Demo mode proxy:** `SQI_proxy = min(attn_vals[spectral] × 300, 100)` Spectral attention weight ∝ signal quality — when artefacts pollute EEG, the model down-weights the EEG tower and up-weights spectral features.

Source: [[raw/Viola_2009_SQI.pdf]]

---

## Attention Fusion (SQI Gate)

```python
# att = softmax(content_logits × (quality + 0.1) / 3.0)
# Three towers: EEG, Physio, Spectral
# quality ∈ (0,1)^3 from learned SQI projection
```

**Key finding (UNIVERSE, n=12, LOSO):** σ(spectral accuracy) = 0.031 — lowest cross-subject variance of the three towers. Spectral features generalize best across individuals.

Source: [[raw/Lawhern_2018_EEGNet.pdf]] · [[raw/Schirrmeister_2017.pdf]]

---

## Model Architecture Summary

```
Input EEG (B,1,4,512) ─▶ EEGNet ──────────────────────▶ f_eeg  (B,32)
Input Physio (B,3,512) ─▶ PhysioCNN ──────────────────▶ f_phys (B,32)
Input Freq (B,36)      ─▶ FreqEncoder ────────────────▶ f_freq (B,32)
SQI (B,6)              ─▶ SQIGate ────▶ quality (B,3)
                                              │
f_eeg, f_phys, f_freq ──▶ AttentionFusion ◀──┘
                                 │
                         fused (B,96) ──▶ workload_head ──▶ P(low, high) (B,2)
                                                                    │
                                                           softmax[:,1] = P(high CW)
                                                                    │
                                                   Workload = 100 × P(high CW)
```

TOWER_DIM = 32, FUSION_DIM = 96 (3 × TOWER_DIM)

---

## Artifact Subspace Reconstruction (ASR)

```python
# Per-subject calibration from resting-state baselines (≥60s required)
asr = asrpy.ASR(sfreq=256.0, cutoff=10.0)  # 10 SD — conservative (Chang et al., 2020)
asr.fit(resting_state_raw)

# Applied per-task after notch + bandpass:
raw_eeg = asr.transform(raw_eeg)
```

ASR reconstructs high-variance subspaces using a clean-data covariance estimate. The 10 SD cutoff preserves neural signal while removing muscle/motion artifacts that contaminate beta-band power. Re-enabled 2026-05-26 after being disabled during debugging.

Source: Chang et al. (2020), *NeuroImage* 213:116614

---

## Calibrated Threshold (Train-Time)

```python
# Grid search over temperature T and threshold on validation set per fold
for T in np.arange(1.0, 3.0, 0.2):
    scaled_logits = logits / T
    probs = softmax(scaled_logits)[:, 1]
    for thresh in np.arange(0.3, 0.75, 0.05):
        f1 = f1_macro(labels, probs >= thresh)
        # keep (T, thresh) with best F1

# Saved to results/calibrated_thresholds.json per holdout subject
```

Temperature scaling reduces overconfidence (Guo et al., 2017). The calibrated threshold replaces the default 0.5 for deployment-realistic accuracy.

---

## Personalized LOSO Simulation (Eval-Time)

Simulates the dashboard's live-mode personalization on holdout test data:

```python
# Warmup: first 5% of test epochs (min 10) — initialize Welford stats
# Eval: remaining 95% — apply sliding personalized threshold

def personalized_threshold(profile):
    return clip(mu + 0.5 * sigma, 0.30, 0.80)

# Welford update per epoch:
count += 1
delta = p - mean
mean += delta / count
M2 += delta * (p - mean)
sigma = sqrt(M2 / max(count - 1, 1))
```

Reports "Personalized Deployed Accuracy" — the metric closest to real-world dashboard performance. Expected to exceed uncalibrated LOSO by +5-15%.

Source: [[raw/Welford_1962.pdf]]

---

## Statistical Tests (LOSO Evaluation)

```python
# Paired Wilcoxon signed-rank test: SANN vs XGBoost per-subject accuracies
stat, p = wilcoxon(sann_accs, xgb_accs)

# Cohen's d effect size
d = mean(sann - xgb) / std(sann - xgb, ddof=1)

# Bootstrap 95% CIs (10,000 resamples, seed=42)
for metric in [acc, f1, auc]:
    boots = [resample.mean() for _ in range(10000)]
    CI = [percentile(boots, 2.5), percentile(boots, 97.5)]
```

Required for publication per Demsar (2006, JMLR) and IEEE TBME editorial standards.