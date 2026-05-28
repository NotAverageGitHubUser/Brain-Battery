# Literature Comparison Audit — Brain Battery v5.0

> **Peer Review Format.** Modelled on IEEE Transactions on Biomedical Engineering editorial criteria.
> Evaluator: Claude (Opus 4.7). Date: 2026-05-26. Codebase hash: `206f765` (main).
> Dataset: UNIVERSE (Anders et al., Scientific Data, 2024). 24 subjects, 174,853 epochs.
> Results source: `results/loso_results.json` (24-fold LOSO, 2026-05-25).

---

## 0 — Manuscript-Level Summary

Brain Battery implements a Subject-Agnostic Neural Network (SANN) for binary cognitive workload classification from consumer-grade EEG (Muse S, 4 channels) and peripheral physiology (Empatica E4). The system pairs a multimodal deep learning backend with a real-time Streamlit dashboard featuring zero-calibration personalization via Welford running statistics.

**LOSO performance: 54.2% ± 8.3% accuracy, AUC 0.563** across 24 subjects. XGBoost baseline: 49.9% ± 8.0%. Both are near chance at the population level without per-subject calibration. The signal exists (3 subjects with AUC > 0.65; best AUC = 0.843 for S01 on the older Benchmark run, 0.336 for S01 on the latest fixed LOSO) but does not generalize across the full cohort under leave-one-subject-out constraints.

---

## 1 — Strengths

### 1.1 Preprocessing Design

**Joint rejection masks.** The pipeline applies identical boolean masks to EEG and physio at every rejection stage (amplitude, dead-channel). This is the correct approach for multimodal alignment and is explicitly documented in the module docstring. Misaligned rejection is a common but rarely discussed source of modality desynchronization in fusion architectures (Zheng & Lu, 2015; SEED dataset errors).

**Exact-zero dead-channel criterion.** Rather than using a positive threshold that would reject quiet-but-real EEG, the pipeline uses `ch_max == 0.0` (float32 exact zero). The mathematical argument is sound: bandpass filtering is a linear operation that cannot produce exactly 0.0 from non-zero input in float32. This is more principled than the fixed-µV thresholds seen in most consumer-EEG pipelines.

**Fatigue as biomarker, not target.** The θ/α ratio is stored as `fatigue_proxy` for display only, not as a classifier target. This correctly separates validated neuroscience biomarkers ([[raw/Klimesch_1999.pdf]]) from machine learning labels — a distinction many workload-detection papers conflate.

### 1.2 Model Architecture

**Multimodal attention fusion with learned quality gating.** The SQI-gated attention mechanism (`att = softmax(logits × (quality + 0.1) / T)`) is a well-motivated design. The quality floor of 0.1 prevents total modality suppression during early training, and the multiplicative gate follows the Multimodal Factorized Model paradigm (Zadeh et al., 2018). Concatenation-based fusion preserves modality subspaces, which is preferable to summation when modalities have different noise profiles.

**Entropy regularization on attention weights.** The term `loss -= 0.05 × H(att)` explicitly penalizes modality collapse. This directly addresses the failure mode documented by Wang et al. (2020): "What Makes Training Multi-Modal Classification Networks Hard?" — where one modality dominates and others receive near-zero gradient. This is uncommon in EEG literature and shows architectural awareness.

**Max-norm constraint on spatial filters.** The weight clipping on EEGNet's spatial convolution (`w.copy_(w * clamp(1/norm, max=1.0))`) faithfully implements the constraint from [[raw/Lawhern_2018_EEGNet.pdf]], Table 1. This prevents spatial filter explosion — particularly important for 4-channel consumer EEG where the spatial dimension is underdetermined.

**Masked cross-entropy for ambiguous labels.** Epochs with label = −1 ("nor low nor high" Likert ratings) pass through the network but are excluded from loss computation. This preserves temporal continuity without injecting noise into the gradient signal. The contrastive loss independently filters these epochs (`valid_con = (y_wl != -1)`). This is cleaner than the common approach of discarding ambiguous epochs entirely.

### 1.3 LOSO Validation

**Per-fold checkpoints (fixed 2026-05-24).** Each holdout subject now has a dedicated checkpoint trained without that subject's data. The prior bug (single checkpoint for all 24 folds) constituted data leakage — its correction is the most impactful methodological fix in the project's history.

**Fold-level z-scoring.** Frequency features and SQI are z-scored using **only training-set statistics** per fold, with test data normalized using those same training statistics. Instance normalization for EEG/physio is fold-independent (per-epoch), which is correct since it doesn't involve cross-epoch statistics. No leakage detected.

**Ablation conditions.** `train.py` supports 6 experimental conditions (`full`, `eeg_only`, `physio_only`, `freq_only`, `no_grl`, `no_sqi`), enabling principled component analysis.

### 1.4 Dashboard Engineering

**Fragment isolation.** The `@st.fragment` decorator on `live_display()` creates a render boundary — the fragment re-executes independently without triggering a full app rerun. Zero `st.*` calls in the sidebar from within the fragment (enforced by code comment). This is the correct Streamlit pattern for real-time dashboards.

**DOM height stabilization.** Explicit `min-height: 195px` on Plotly chart containers, skeleton loader pre-population of all slots, and fixed deque-based rolling windows (100 samples = 200 seconds). This prevents the layout jitter that plagues most Streamlit dashboards.

**Welford personalization.** The online mean/variance algorithm ([[raw/Welford_1962.pdf]]) enables zero-calibration adaptation: the threshold migrates from a population prior (0.5) to a personalized `μ + 0.5σ` (clamped [0.30, 0.80]) as samples accumulate. This is the correct answer to the "prediction collapse at 0.5 threshold" problem — the LOSO numbers are the zero-calibration floor, not the deployed performance.

---

## 2 — Methodological Gaps vs. SOTA

### 2.1 Preprocessing: ASR Disabled

**Finding:** Artifact Subspace Reconstruction is imported, calibrated per-subject from resting-state baselines, but the transform call is disabled (`if False: # ASR disabled for debugging` at `preprocessing1.py:640`). The pipeline relies exclusively on hard amplitude thresholds (150 µV) and dead-channel detection.

**SOTA benchmark:** Schirrmeister et al. (2017) recommend ASR or ICA-based artifact cleaning as a minimum standard for EEG deep learning. Chang et al. (2020) demonstrate that ASR with cutoff 10–20 SD removes muscle artifacts while preserving neural signal in naturalistic settings. Holm et al. (2009) show that theta/alpha workload biomarkers are particularly sensitive to EMG contamination in the 15–30 Hz range — contamination that bandpass filtering alone cannot separate from legitimate beta activity.

**Impact:** Without ASR, muscle artifacts inflate high-frequency power, which directly contaminates the β/(θ+α) ratio and beta band power in the 33-dim PSD feature vector. This likely contributes to the HIGH-workload prediction bias (≥95% of epochs predicted HIGH at 0.5 threshold) — artifactual beta elevation looks like cognitive engagement.

**Severity: HIGH.** This is the single largest methodological gap.

### 2.2 Instance Normalization: Fold-Independence Tradeoff

**Finding:** EEG and physio undergo per-epoch instance normalization computed once at dataset initialization, independent of fold assignment. The normalization is:

```python
eeg_mean = eeg.mean(axis=(1, 2), keepdims=True)
eeg_std  = eeg.std(axis=(1, 2), keepdims=True) + 1e-8
normed   = np.clip((eeg - eeg_mean) / eeg_std, -5.0, 5.0)
```

**SOTA benchmark:** Schirrmeister et al. (2017) use exponential moving standardization with decay factor 0.999 over the temporal axis — this captures slow drift while preserving inter-epoch amplitude differences that carry workload information. Per-epoch instance norm (your approach) is more aggressive: it removes all absolute amplitude information, leaving only relative waveform shape.

**Impact:** The ±5σ clipping is reasonable, but per-epoch instance norm destroys the absolute power differences between low and high workload states. If Subject A's "high workload" produces 40 µV alpha and Subject B's "low workload" produces 80 µV alpha, instance norm makes these look identical in shape — which is exactly what you want for subject-agnostic generalization. However, it also destroys the within-subject amplitude gradient that PSD features rely on. Since PSD features are computed BEFORE instance norm (from raw filtered EEG), this is only a concern for the EEGNet tower, not the FreqEncoder.

**Severity: LOW.** The architecture separates temporal (EEGNet, normalized) from spectral (FreqEncoder, unnormalized PSD) information. The SQI-gated fusion can learn to weight accordingly.

### 2.3 EEGNet Deviations from Reference

**Finding:** The EEGNet implementation doubles F1 (16 vs. 8) and F2 (32 vs. 16) relative to [[raw/Lawhern_2018_EEGNet.pdf]], and substitutes ReLU for ELU due to DirectML backend limitations.

**SOTA benchmark:** Lawhern et al. (2018) demonstrate that EEGNet-8,2 generalizes best when parameter count is kept low for small datasets. The doubling of F1/F2 quadruples the parameter count of the temporal-spatial block. For 24 subjects with highly variable epoch counts (1,655–11,085), overfitting risk increases.

**On activation function:** Clevert et al. (2016) show ELU provides ~1–2% accuracy improvement over ReLU in deep networks by avoiding the dying-ReLU problem and producing negative outputs that push mean activations toward zero. For a 4-channel EEG with limited spatial complexity, this difference is likely marginal.

**SE block placement:** The SE block is applied AFTER AdaptiveAvgPool2d((1,1)) and dropout — i.e., on a (B, 32, 1, 1) tensor. At this point the spatial dimensions are already collapsed to scalars, so the SE block is performing channel-wise rescaling on the final feature vector, not on spatially resolved feature maps as in Hu et al. (2018). This is functionally equivalent to a learned feature importance weighting, not spatial attention. Whether this is beneficial or redundant with the downstream attention fusion is an open empirical question.

**Severity: MEDIUM.** The over-parameterization of EEGNet may explain part of the high cross-subject variance (±8.3%). Ablation comparing F1=8/F2=16 vs. current F1=16/F2=32 would clarify.

### 2.4 Domain Adversarial Training: Subject Count Mismatch

**Finding:** The domain adversarial head classifies into `n_train_subjects` classes per fold (11 subjects when 1 is held out of 12 per preprocessing half, or 23 when running the merged 24-subject set). The GRL alpha ramps from 0 to 1.0 over 48 epochs with effective loss weight capped at 0.02.

**SOTA benchmark:** Ganin et al. (2016) recommend GRL alpha values of 0.1–1.0 with the sigmoid schedule you use. However, domain adversarial training with 23 classes (subjects) as the domain is an unconventional choice. Standard BCI domain adaptation treats each subject as a binary domain (source vs. target) per Fahimi et al. (2019) and uses Maximum Mean Discrepancy (MMD) or CORAL alignment rather than subject classification.

**Impact:** The effective loss weight of 0.02 is very low. At this magnitude, the adversarial gradient is unlikely to meaningfully reshape the learned representations. The recent domain adaptation literature (Zhao et al., 2021; Kostas et al., 2021) suggests adversarial loss weights of 0.1–0.5 for EEG domain adaptation, with multi-class subject discrimination requiring correspondingly higher weights.

**Severity: MEDIUM.** The GRL may be functionally inert at λ_eff = 0.02. Recommend ablation comparing current vs. λ_eff ∈ {0.05, 0.1, 0.2} or replacing subject classification with MMD alignment.

### 2.5 Contrastive Loss: Low Weight, Single-Label

**Finding:** Supervised contrastive loss (NT-Xent, T=0.5) at λ_con = 0.001 on workload labels only. Active only after 12-epoch warmup.

**SOTA benchmark:** Jiang et al. (2023) and Eldele et al. (2023) demonstrate that contrastive pre-training with λ ∈ [0.1, 1.0] substantially improves EEG representation quality, particularly for cross-subject generalization. At λ = 0.001, the contrastive gradient is ~1000× weaker than the classification gradient — this is a regularizer at best, not a representation learning objective.

Additionally, using only workload labels for positive pair selection ignores the stress label and physiological similarity. Multi-label or multi-view contrastive learning (Tian et al., 2020) would create richer positive pairs.

**Severity: LOW-MEDIUM.** The contrastive loss exists but is likely too weak to materially influence the learned embedding space.

### 2.6 Statistical Reporting

**Finding:** Results report mean ± std across 24 folds. No confidence intervals, no paired statistical tests (Wilcoxon signed-rank or permutation test for SANN vs. XGBoost), no effect sizes.

**SOTA benchmark:** Demšar (2006, JMLR) establishes that comparison of classifiers over multiple datasets (or subjects, in LOSO) requires non-parametric paired tests. IEEE TBME and JNE increasingly require 95% confidence intervals and effect sizes for acceptance. Combrisson & Jerbi (2015) provide the chance-level significance threshold for binary classification: with 153,669 valid epochs, the 95% significance threshold is ~50.25% — which SANN clears (54.2%) but the margin is not tested for statistical significance across subjects.

**Severity: HIGH for publication.** Adding a paired Wilcoxon test and bootstrap 95% CIs is required before submission.

### 2.7 Threshold Inconsistency Between Train and Eval

**Finding:** `train.py` performs per-fold threshold calibration via grid search over T ∈ [1.0, 3.0] and threshold ∈ [0.3, 0.75], maximizing F1 on the validation set. However, `eval_loso.py` evaluates at a hardcoded threshold of 0.5 — it does not load or apply the calibrated thresholds.

**Impact:** This means the LOSO results understate the model's calibrated performance. The prediction collapse (≥95% HIGH at threshold 0.5) would likely be mitigated by using the per-fold optimized thresholds. The dashboard's live mode solves this with Welford personalization, but the published LOSO numbers do not reflect this.

**Severity: MEDIUM.** The uncalibrated LOSO accuracy is the zero-calibration floor. Reporting both calibrated and uncalibrated accuracy would give a more honest picture.

### 2.8 Welch PSD Parameters

**Finding:** PSD features are computed via `scipy.signal.welch` with default parameters on 2-second epochs (512 samples at 256 Hz). The 33-feature vector includes 5 frequency bands × 4 channels = 20 log-band-powers, 4 β/(θ+α) ratios, 4 θ/α ratios, and 5 frontal asymmetry values.

**SOTA benchmark:** Holm et al. (2009) recommend a minimum of 4-second windows for stable theta/alpha estimates. At 2 seconds (512 samples, 256 Hz), the frequency resolution is 0.5 Hz, which is adequate for band-level features but marginal for individual alpha peak detection. Schirrmeister et al. (2017) note that PSD features from short windows have high variance and recommend overlap-add with Hanning windows and ≥50% overlap.

The 2-second non-overlapping epoch design is a reasonable tradeoff for real-time inference (the dashboard needs 2-second latency), but the spectral features suffer from higher variance than longer-window alternatives.

**Severity: LOW.** Acceptable for a real-time system. Longer windows would improve spectral stability but increase latency.

### 2.9 No Transfer Learning or Pre-Training

**Finding:** All models are trained from scratch per LOSO fold. No pre-training on large EEG corpora.

**SOTA benchmark:** Kostas et al. (2021) "BENDR" demonstrate that self-supervised pre-training on the Temple University Hospital EEG corpus, followed by fine-tuning, improves cross-subject BCI accuracy by 5–15%. LaBraM (Jiang et al., 2024) extends this to a foundation model paradigm. Both approaches are particularly beneficial for low-channel-count consumer EEG where per-subject data is limited.

**Severity: MEDIUM.** Pre-training is the most likely single change to substantially improve LOSO accuracy. However, it requires a large external EEG corpus compatible with 4-channel Muse montage, which is non-trivial.

---

## 3 — Actionable Architectural Upgrades

Ranked by expected impact on LOSO accuracy and publication readiness.

### 3.1 Re-enable ASR [Impact: HIGH | Effort: LOW]

The infrastructure exists. Change `if False:` to `if USE_ASR and asr is not None:` in both preprocessing scripts. Add try/except fallback for numerical edge cases. Reprocess data and retrain to measure the effect on:
- Prediction collapse at 0.5 threshold (expect reduction)
- Mean AUC (expect +0.02–0.05 from reduced EMG contamination)
- Cross-subject variance (expect reduction)

Files: `preprocessing1.py:638-641`, `preprocessing2.py:638-641`.

### 3.2 Apply Calibrated Thresholds in Eval [Impact: MEDIUM | Effort: LOW]

Save per-fold (T, threshold) from `train.py`'s `_calibrate_threshold()` to a JSON file. Load in `eval_loso.py` and report both calibrated and uncalibrated metrics. This requires no retraining.

Files: `train.py:930-977`, `eval_loso.py:355-365`.

### 3.3 Add Statistical Tests [Impact: HIGH for publication | Effort: LOW]

After LOSO evaluation, compute:
1. **Paired Wilcoxon signed-rank test** on per-subject accuracies (SANN vs. XGBoost).
2. **Bootstrap 95% CIs** (10,000 resamples) on mean accuracy, F1, AUC.
3. **Cohen's d** effect size for the SANN-XGBoost difference.
4. **Chance-level significance** per Combrisson & Jerbi (2015): for N epochs per subject, compute the binomial 95% threshold and flag subjects that fail.

Add to `eval_loso.py` and include in `loso_results.json`.

### 3.4 Increase GRL Effective Weight [Impact: MEDIUM | Effort: LOW]

Change `lam_domain = 0.2 * LAMBDA_DOMAIN * ramp` (max 0.02) to `lam_domain = LAMBDA_DOMAIN * ramp` (max 0.1). This 5× increase brings the adversarial loss into the range recommended by Ganin et al. (2016) and Fahimi et al. (2019).

Alternatively, replace subject-classification GRL with Maximum Mean Discrepancy (MMD) loss between subject distributions in the fused embedding space — this avoids the multi-class classification overhead.

File: `train.py:712-715`.

### 3.5 Ablate EEGNet Capacity [Impact: MEDIUM | Effort: MEDIUM]

Run LOSO with the reference EEGNet-8,2 parameters (F1=8, F2=16) alongside the current doubled configuration. Compare:
- Mean accuracy and AUC
- Cross-subject variance (hypothesis: smaller network → lower variance, better generalization)
- Per-subject outlier rate

Add as an ablation condition in `train.py` alongside the existing 6 conditions.

File: `train.py:390-425`.

### 3.6 Increase Contrastive Loss Weight [Impact: LOW-MEDIUM | Effort: LOW]

Change `LAMBDA_CONTRAST = 0.001` to `0.01` or `0.05`. Monitor for training instability (the T=0.5 temperature should prevent gradient explosion). Consider extending positive pair selection to include both workload and stress labels (multi-label SupCon).

File: `train.py:111`.

### 3.7 Self-Supervised Pre-Training [Impact: HIGH | Effort: HIGH]

Implement a two-stage training protocol:
1. **Pre-train** with a self-supervised objective (masked channel prediction or temporal contrastive) on ALL 24 subjects' unlabeled data (including ambiguous-label epochs).
2. **Fine-tune** per LOSO fold on labeled data only.

This leverages the 21,184 ambiguous-label epochs currently excluded from training. The Muse 4-channel montage is too sparse for BENDR-style pre-training on external datasets without careful channel interpolation.

### 3.8 Dashboard: CSS Variables and Accessibility [Impact: LOW | Effort: LOW]

1. Consolidate the 10+ hardcoded instances of `#00CC77`, `#E09000`, `#E05050` into CSS custom properties (`:root { --color-low: #00CC77; ... }`).
2. Add ARIA labels to custom HTML components (energy bar, pills) for screen reader support.
3. Verify WCAG AAA contrast ratios on secondary text (`#4B5563` on `#0A0C10` is borderline).

File: `dashboard.py:148-645`.

### 3.9 Simulate Live-Mode Personalization in LOSO [Impact: HIGH | Effort: MEDIUM]

The dashboard's Welford personalization is the actual deployed inference strategy, but LOSO evaluates raw model output at a fixed 0.5 threshold. To report deployment-realistic accuracy:

1. For each holdout subject, split their test data into a calibration window (first 5% of epochs) and evaluation window (remaining 95%).
2. Run Welford updates on the calibration window to estimate per-subject μ and σ.
3. Apply personalized threshold `μ + 0.5σ` to the evaluation window.
4. Report personalized LOSO accuracy alongside the zero-calibration LOSO accuracy.

This gives reviewers confidence that the deployed system performs materially better than the raw LOSO floor.

---

## 4 — Summary Verdict

| Dimension | Rating | Key Issue |
|-----------|--------|-----------|
| **Preprocessing** | B− | Sound design, but ASR disabled → artifacts contaminate spectral features |
| **Feature Engineering** | B+ | Well-motivated 33+3 PSD vector; Welch params adequate for 2s real-time |
| **Model Architecture** | A− | Novel SQI-gated fusion + entropy regularization; EEGNet over-parameterized |
| **Validation** | B | Correct LOSO with leakage prevention; needs statistical tests and threshold consistency |
| **Dashboard** | A | Professional-grade fragment isolation, personalization, and DOM stabilization |
| **Publication Readiness** | C+ | Missing: ASR, statistical CIs, calibrated-threshold reporting, paired tests |

**Bottom line:** The architecture is more sophisticated than most published consumer-EEG workload classifiers. The SQI-gated fusion, entropy regularization, and Welford personalization are genuine contributions. However, the disabled ASR, absent statistical tests, and threshold inconsistency between training and evaluation would draw immediate reviewer objections. The gap between LOSO accuracy (54.2%) and deployed personalized accuracy is likely large but currently unmeasured — this is both the project's biggest weakness (for a paper) and its biggest strength (for a product).

---

## References (Linked to raw/)

- [[raw/Lawhern_2018_EEGNet.pdf]] — EEGNet reference architecture, max-norm constraint
- [[raw/Klimesch_1999.pdf]] — θ/α ratio as fatigue biomarker
- [[raw/Welford_1962.pdf]] — Online mean/variance algorithm
- [[raw/Viola_2009_SQI.pdf]] — Signal quality heuristics

### External (not in raw/, cited by DOI or venue)

- Anders et al. (2024). UNIVERSE dataset. *Scientific Data*.
- Chang et al. (2020). ASR cutoff recommendations. *NeuroImage* 213:116614.
- Clevert et al. (2016). ELU activation. *ICLR 2016*.
- Combrisson & Jerbi (2015). Chance-level significance. *J Neurosci Methods* 250:126–136.
- Demšar (2006). Statistical comparisons of classifiers. *JMLR* 7:1–30.
- Eldele et al. (2023). Self-supervised contrastive EEG. *IEEE TNNLS*.
- Fahimi et al. (2019). Domain adaptation for motor imagery BCI. *IEEE Access* 7:36234–36246.
- Ganin et al. (2016). Domain-adversarial training. *JMLR* 17(59):1–35.
- Holm et al. (2009). Beta-ratio workload metric. *Int J Psychophysiol* 73(3):209–217.
- Hu et al. (2018). Squeeze-and-Excitation Networks. *CVPR 2018*.
- Jiang et al. (2023, 2024). Contrastive/foundation model for EEG. *NeurIPS*.
- Kostas et al. (2021). BENDR: self-supervised EEG pre-training. *Frontiers in Human Neuroscience*.
- Schirrmeister et al. (2017). Deep learning with EEG. *Human Brain Mapping* 38(11):5391–5420.
- Tian et al. (2020). Multi-view contrastive learning. *ECCV 2020*.
- Wang et al. (2020). Multi-modal training difficulty. *CVPR 2020*.
- Zadeh et al. (2018). Multimodal factorized model. *ACL 2018*.
- Zhao et al. (2021). Domain adaptation for EEG. *IEEE TBME*.
- Zheng & Lu (2015). SEED dataset, emotion EEG. *IEEE Trans Affective Computing*.
