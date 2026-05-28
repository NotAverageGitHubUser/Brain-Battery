# Benchmarks — LOSO 2026-05-26 (with statistical tests + personalization)

> Source: `results/loso_results.json`. 24 subjects, 153,669 valid epochs (21,184 ambiguous dropped). DirectML (RX 6800). Checkpoints trained with pre-refactor loss weights (GRL max 0.02, contrastive 0.001). ASR not yet applied to data (preprocessing pending on Kaggle).

## Headline

| Model | Mean acc | 95% CI | Std | Mean F1 | Mean AUC |
|-------|----------|--------|-----|---------|----------|
| **SANN** | **54.2%** | [50.7%, 57.3%] | ±8.3% | 0.513 | 0.566 |
| SANN personalized | **54.7%** | — | — | 0.470 | — |
| XGBoost | 49.9% | [46.4%, 52.8%] | ±8.0% | 0.540 | 0.527 |

**SANN vs XGBoost: Wilcoxon p = 0.013, Cohen's d = 0.45** (medium effect). The difference is statistically significant at the 5% level.

SANN beats XGBoost by **+4.3 pp** on accuracy with comparable variance. SANN's entire 95% CI is above chance (50%).

## Personalization simulation

Welford warmup on first 5% of each holdout subject's epochs, then sliding threshold (μ + 0.5σ, clamped [0.30, 0.80]) on the remaining 95%.

**Mean personalized accuracy: 54.7%** — modest +0.5 pp overall, but large wins on specific subjects:

| Subject | Uncalibrated | Personalized | Delta |
|---------|-------------|-------------|-------|
| **S11** | 61.7% | **67.2%** | +5.5 |
| **S21** | 33.4% | **42.6%** | +9.2 |
| **S07** | 55.9% | **60.1%** | +4.2 |
| **S04** | 61.2% | **63.0%** | +1.8 |
| S18 | 60.7% | 52.1% | −8.6 |
| S01 | 32.7% | 31.6% | −1.1 |

Personalization helps most on subjects with extreme class imbalance (S21 had only 4.4% high-CW prevalence). It hurts when the subject's CW distribution is far from normal or shifts rapidly over the session.

## Statistical tests

| Test | Value | Interpretation |
|------|-------|----------------|
| **Wilcoxon signed-rank** | W=56.0, **p=0.013** | Significant at α=0.05 |
| **Cohen's d** | **0.45** | Medium effect size |
| **SANN acc 95% CI** | [50.7%, 57.3%] | Entirely above chance |
| **XGB acc 95% CI** | [46.4%, 52.8%] | Straddles chance |
| **SANN F1 95% CI** | [45.6%, 57.3%] | — |
| **SANN AUC 95% CI** | [52.2%, 61.0%] | Above 0.5 |

Bootstrap CIs computed with 10,000 resamples (seed=42).

## Per-subject SANN (24-fold LOSO)

| Subject | n | acc | F1 | AUC | Pers. acc |
|---------|------|-------|-------|-------|-----------|
| S00 | 6441 | 51.8% | 0.620 | 0.535 | 55.3% |
| S01 | 7891 | 32.7% | 0.301 | 0.336 | 31.6% |
| S02 | 1910 | 49.2% | 0.454 | 0.510 | 50.4% |
| S03 | 5389 | 61.1% | 0.690 | 0.611 | 57.3% |
| S04 | 3945 | 61.2% | 0.509 | 0.674 | 63.0% |
| S05 | 7510 | 46.3% | 0.531 | 0.440 | 43.7% |
| S06 | 8820 | 61.8% | 0.732 | 0.631 | 57.6% |
| S07 | 1655 | 55.9% | 0.530 | 0.625 | 60.1% |
| S08 | 6496 | 55.2% | 0.605 | 0.558 | 53.3% |
| S09 | 5603 | 52.2% | 0.467 | 0.597 | 52.5% |
| S10 | 5996 | 52.2% | 0.531 | 0.545 | 55.4% |
| **S11** | 3551 | 61.7% | 0.527 | **0.712** | **67.2%** |
| S12 | 8244 | 60.4% | 0.639 | 0.648 | 59.5% |
| S13 | 10802 | 50.5% | 0.485 | 0.492 | 49.8% |
| S14 | 7300 | 61.6% | 0.456 | 0.645 | 62.0% |
| S15 | 8119 | 43.6% | 0.341 | 0.463 | 51.8% |
| S16 | 5141 | 55.0% | 0.626 | 0.564 | 51.8% |
| **S17** | 10375 | **64.9%** | 0.686 | **0.765** | **64.9%** |
| S18 | 11085 | 60.7% | 0.709 | 0.658 | 52.1% |
| S19 | 1782 | 54.9% | 0.233 | 0.582 | 57.1% |
| S20 | 5810 | 56.5% | 0.436 | 0.568 | 58.7% |
| **S21** | 6891 | 33.4% | 0.124 | 0.244 | 42.6% |
| S22 | 7949 | 56.5% | 0.566 | 0.585 | 56.9% |
| S23 | 4964 | 61.0% | 0.609 | 0.643 | 59.1% |

**Best:** S17 (64.9%, AUC 0.765) — strong generalization.
**Worst:** S01 (32.7%, AUC 0.336), S21 (33.4%, AUC 0.244) — extreme class imbalance.

## Pending improvements

After retraining with the updated loss weights (GRL 5x, contrastive 50x) and ASR-processed data:
1. **Calibrated threshold accuracy** — per-fold T and threshold from train.py (currently no `calibrated_thresholds.json`)
2. **ASR impact** — compare with/without artifact cleaning on beta-band contamination
3. Updated personalization results with ASR-cleaned model outputs

## Related

- [[Literature_Comparison_Audit]] — full peer review of methodology
- [[Math_and_Metrics]] — formulas for personalization, ASR, statistical tests
- [[Troubleshooting]] — DirectML errors, fragment jitter
- `Log 2.md` — session notes
