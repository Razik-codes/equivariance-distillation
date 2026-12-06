# Pilot study: tables

Commits: 6068d7c88cbae7b39f13f2a679cc060c931be37a, d30f9492cf2ea2148e92d7651ab5830e247d5b7b. Runs with a dirty tree: teacher_g_seed1. Epochs: 15.

## 1. Primary tests (H1–H4)

Mean of per-seed paired differences, n = 5 seeds, 95% t-interval (df = 4), two-sided t-test, Holm over the four tests. Power is low with n = 5. Accuracy in percentage points; invariance KL in nats, negated so that positive = more invariant. Verdicts per Deviations 2026-12-06.

| H | Contrast | Metric | Mean [95% CI] | p | p (Holm) | Verdict |
|---|---|---|---|---|---|---|
| H1 | A2 − A0 | in_dist_accuracy | -0.00 [-0.10, 0.10] | 0.957 | 0.957 | inconclusive |
| H2 | A2 − A3 | invariance_kl.mean | 2.6857 [2.5846, 2.7868] | 2.03e-07 | 8.1e-07 | supported |
| H3 | A4 − A1 | invariance_kl.mean | 0.0092 [0.0047, 0.0136] | 0.0047 | 0.00939 | supported |
| H4 | (A4 − A5) − (A2 − A3) | invariance_kl.mean | -0.1695 [-0.2053, -0.1336] | 0.000195 | 0.000585 | contradicted |

Same contrasts with classes 6 and 9 removed (intervals only, not tested):

| H | Contrast | Metric | Mean [95% CI] |
|---|---|---|---|
| H1 | A2 − A0 | in_dist_accuracy | 0.04 [-0.02, 0.10] |
| H2 | A2 − A3 | invariance_kl.mean | 2.1681 [2.0949, 2.2412] |
| H3 | A4 − A1 | invariance_kl.mean | 0.0091 [0.0068, 0.0114] |
| H4 | (A4 − A5) − (A2 − A3) | invariance_kl.mean | -0.1748 [-0.2219, -0.1276] |

## 2. Secondary contrasts (consistency; intervals only, no tests)

Percentage points; positive = more invariant.

| H | Contrast | Subset | Metric | Mean [95% CI] |
|---|---|---|---|---|
| H1 | A2 − A0 | all_classes | consistency.mean | 24.42 [23.40, 25.45] |
| H1 | A2 − A0 | all_classes | consistency.exact | 43.43 [41.89, 44.97] |
| H1 | A2 − A0 | all_classes | consistency.other | 21.57 [20.59, 22.56] |
| H1 | A2 − A0 | all_classes | consistency_on_correct.mean | pending: computed after the study from saved checkpoints |
| H1 | A2 − A0 | all_classes | consistency_on_correct.exact | pending: computed after the study from saved checkpoints |
| H1 | A2 − A0 | all_classes | consistency_on_correct.other | pending: computed after the study from saved checkpoints |
| H1 | A2 − A0 | without_6_9 | consistency.mean | 24.77 [23.72, 25.82] |
| H1 | A2 − A0 | without_6_9 | consistency.exact | 43.07 [41.32, 44.82] |
| H1 | A2 − A0 | without_6_9 | consistency.other | 22.03 [21.02, 23.03] |
| H1 | A2 − A0 | without_6_9 | consistency_on_correct.mean | pending: computed after the study from saved checkpoints |
| H1 | A2 − A0 | without_6_9 | consistency_on_correct.exact | pending: computed after the study from saved checkpoints |
| H1 | A2 − A0 | without_6_9 | consistency_on_correct.other | pending: computed after the study from saved checkpoints |
| H2 | A2 − A3 | all_classes | consistency.mean | 25.60 [24.52, 26.67] |
| H2 | A2 − A3 | all_classes | consistency.exact | 44.52 [42.69, 46.36] |
| H2 | A2 − A3 | all_classes | consistency.other | 22.76 [21.76, 23.76] |
| H2 | A2 − A3 | all_classes | consistency_on_correct.mean | pending: computed after the study from saved checkpoints |
| H2 | A2 − A3 | all_classes | consistency_on_correct.exact | pending: computed after the study from saved checkpoints |
| H2 | A2 − A3 | all_classes | consistency_on_correct.other | pending: computed after the study from saved checkpoints |
| H2 | A2 − A3 | without_6_9 | consistency.mean | 25.88 [25.04, 26.72] |
| H2 | A2 − A3 | without_6_9 | consistency.exact | 43.87 [42.02, 45.73] |
| H2 | A2 − A3 | without_6_9 | consistency.other | 23.18 [22.35, 24.00] |
| H2 | A2 − A3 | without_6_9 | consistency_on_correct.mean | pending: computed after the study from saved checkpoints |
| H2 | A2 − A3 | without_6_9 | consistency_on_correct.exact | pending: computed after the study from saved checkpoints |
| H2 | A2 − A3 | without_6_9 | consistency_on_correct.other | pending: computed after the study from saved checkpoints |
| H3 | A4 − A1 | all_classes | consistency.mean | 0.62 [0.26, 0.98] |
| H3 | A4 − A1 | all_classes | consistency.exact | 0.78 [0.38, 1.18] |
| H3 | A4 − A1 | all_classes | consistency.other | 0.60 [0.24, 0.95] |
| H3 | A4 − A1 | all_classes | consistency_on_correct.mean | pending: computed after the study from saved checkpoints |
| H3 | A4 − A1 | all_classes | consistency_on_correct.exact | pending: computed after the study from saved checkpoints |
| H3 | A4 − A1 | all_classes | consistency_on_correct.other | pending: computed after the study from saved checkpoints |
| H3 | A4 − A1 | without_6_9 | consistency.mean | 0.46 [0.22, 0.70] |
| H3 | A4 − A1 | without_6_9 | consistency.exact | 0.53 [0.29, 0.78] |
| H3 | A4 − A1 | without_6_9 | consistency.other | 0.45 [0.21, 0.69] |
| H3 | A4 − A1 | without_6_9 | consistency_on_correct.mean | pending: computed after the study from saved checkpoints |
| H3 | A4 − A1 | without_6_9 | consistency_on_correct.exact | pending: computed after the study from saved checkpoints |
| H3 | A4 − A1 | without_6_9 | consistency_on_correct.other | pending: computed after the study from saved checkpoints |
| H4 | (A4 − A5) − (A2 − A3) | all_classes | consistency.mean | 15.12 [14.80, 15.43] |
| H4 | (A4 − A5) − (A2 − A3) | all_classes | consistency.exact | 20.28 [19.77, 20.78] |
| H4 | (A4 − A5) − (A2 − A3) | all_classes | consistency.other | 14.34 [13.95, 14.74] |
| H4 | (A4 − A5) − (A2 − A3) | all_classes | consistency_on_correct.mean | pending: computed after the study from saved checkpoints |
| H4 | (A4 − A5) − (A2 − A3) | all_classes | consistency_on_correct.exact | pending: computed after the study from saved checkpoints |
| H4 | (A4 − A5) − (A2 − A3) | all_classes | consistency_on_correct.other | pending: computed after the study from saved checkpoints |
| H4 | (A4 − A5) − (A2 − A3) | without_6_9 | consistency.mean | 10.29 [9.83, 10.76] |
| H4 | (A4 − A5) − (A2 − A3) | without_6_9 | consistency.exact | 15.17 [14.33, 16.01] |
| H4 | (A4 − A5) − (A2 − A3) | without_6_9 | consistency.other | 9.56 [8.95, 10.17] |
| H4 | (A4 − A5) − (A2 − A3) | without_6_9 | consistency_on_correct.mean | pending: computed after the study from saved checkpoints |
| H4 | (A4 − A5) − (A2 − A3) | without_6_9 | consistency_on_correct.exact | pending: computed after the study from saved checkpoints |
| H4 | (A4 − A5) − (A2 − A3) | without_6_9 | consistency_on_correct.other | pending: computed after the study from saved checkpoints |

## 3. Per-model metrics (mean ± SD over 5 seeds, test set)

Accuracy and consistency in %, invariance KL in nats. Teachers: raw logits (no τ).

### all_classes

| Model | Parameters | in_dist_accuracy | rotated_accuracy.mean | rotated_accuracy.at_0 | rotated_accuracy.exact | rotated_accuracy.other | consistency.mean | consistency.exact | consistency.other | invariance_kl.mean | invariance_kl.exact | invariance_kl.other | consistency_on_correct.mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A0 | 390890 | 99.14 ± 0.05 | 57.98 ± 0.56 | 99.33 ± 0.07 | 31.67 ± 0.98 | 59.86 ± 0.54 | 56.23 ± 0.59 | 31.68 ± 0.98 | 59.91 ± 0.54 | 2.4750 ± 0.0311 | 3.6882 ± 0.0656 | 2.2931 ± 0.0273 | pending |
| A1 | 390890 | 96.92 ± 0.04 | 96.68 ± 0.27 | 96.69 ± 0.17 | 96.54 ± 0.48 | 96.70 ± 0.25 | 97.64 ± 0.35 | 97.95 ± 0.39 | 97.60 ± 0.34 | 0.0358 ± 0.0052 | 0.0238 ± 0.0054 | 0.0376 ± 0.0052 | pending |
| A2 | 390890 | 99.13 ± 0.04 | 81.17 ± 0.40 | 99.15 ± 0.04 | 74.84 ± 0.86 | 81.22 ± 0.38 | 80.65 ± 0.42 | 75.11 ± 0.86 | 81.49 ± 0.38 | 0.4918 ± 0.0122 | 0.6290 ± 0.0192 | 0.4713 ± 0.0120 | pending |
| A3 | 390890 | 98.96 ± 0.03 | 56.84 ± 0.46 | 99.18 ± 0.06 | 30.57 ± 0.87 | 58.67 ± 0.44 | 55.06 ± 0.48 | 30.59 ± 0.85 | 58.73 ± 0.43 | 3.1775 ± 0.0759 | 4.7079 ± 0.1588 | 2.9480 ± 0.0655 | pending |
| A4 | 390890 | 97.49 ± 0.16 | 97.27 ± 0.07 | 97.44 ± 0.10 | 97.41 ± 0.12 | 97.24 ± 0.07 | 98.26 ± 0.08 | 98.73 ± 0.10 | 98.19 ± 0.08 | 0.0267 ± 0.0018 | 0.0144 ± 0.0021 | 0.0285 ± 0.0018 | pending |
| A5 | 390890 | 98.93 ± 0.05 | 59.20 ± 0.64 | 99.09 ± 0.05 | 33.87 ± 1.07 | 61.00 ± 0.62 | 57.55 ± 0.67 | 33.92 ± 1.09 | 61.09 ± 0.62 | 2.5429 ± 0.0905 | 3.7380 ± 0.1662 | 2.3636 ± 0.0795 | pending |
| teacher_g | 517962 | 98.76 ± 0.04 | 98.60 ± 0.06 | 98.75 ± 0.06 | 98.75 ± 0.06 | 98.57 ± 0.06 | 99.17 ± 0.08 | 100.00 ± 0.00 | 99.05 ± 0.09 | 0.0113 ± 0.0005 | 0.0000 ± 0.0000 | 0.0130 ± 0.0006 | pending |
| teacher_n | 98682 | 98.98 ± 0.03 | 57.38 ± 0.57 | 99.17 ± 0.06 | 31.07 ± 0.96 | 59.23 ± 0.58 | 55.62 ± 0.58 | 31.10 ± 0.94 | 59.29 ± 0.57 | 2.5855 ± 0.0284 | 3.8410 ± 0.0775 | 2.3972 ± 0.0254 | pending |

### without_6_9

| Model | Parameters | in_dist_accuracy | rotated_accuracy.mean | rotated_accuracy.at_0 | rotated_accuracy.exact | rotated_accuracy.other | consistency.mean | consistency.exact | consistency.other | invariance_kl.mean | invariance_kl.exact | invariance_kl.other | consistency_on_correct.mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A0 | 390890 | 99.18 ± 0.05 | 62.47 ± 0.82 | 99.37 ± 0.04 | 37.13 ± 1.32 | 64.43 ± 0.80 | 60.89 ± 0.85 | 37.12 ± 1.31 | 64.45 ± 0.79 | 1.9897 ± 0.0325 | 3.1073 ± 0.0509 | 1.8221 ± 0.0301 | pending |
| A1 | 390890 | 97.76 ± 0.09 | 97.66 ± 0.17 | 97.54 ± 0.22 | 97.54 ± 0.28 | 97.68 ± 0.15 | 98.21 ± 0.24 | 98.47 ± 0.23 | 98.17 ± 0.24 | 0.0303 ± 0.0035 | 0.0196 ± 0.0028 | 0.0319 ± 0.0037 | pending |
| A2 | 390890 | 99.22 ± 0.03 | 86.03 ± 0.22 | 99.24 ± 0.04 | 79.98 ± 0.92 | 86.28 ± 0.25 | 85.66 ± 0.22 | 80.19 ± 0.90 | 86.48 ± 0.25 | 0.3752 ± 0.0089 | 0.5236 ± 0.0188 | 0.3529 ± 0.0104 | pending |
| A3 | 390890 | 99.04 ± 0.04 | 61.41 ± 0.66 | 99.26 ± 0.08 | 36.32 ± 1.32 | 63.28 ± 0.61 | 59.78 ± 0.69 | 36.31 ± 1.31 | 63.30 ± 0.62 | 2.5433 ± 0.0616 | 3.9235 ± 0.1663 | 2.3362 ± 0.0495 | pending |
| A4 | 390890 | 98.20 ± 0.05 | 98.06 ± 0.06 | 98.11 ± 0.04 | 98.14 ± 0.07 | 98.04 ± 0.06 | 98.67 ± 0.08 | 99.00 ± 0.07 | 98.62 ± 0.08 | 0.0212 ± 0.0019 | 0.0114 ± 0.0015 | 0.0227 ± 0.0020 | pending |
| A5 | 390890 | 99.01 ± 0.04 | 63.98 ± 0.81 | 99.15 ± 0.03 | 39.92 ± 1.35 | 65.83 ± 0.78 | 62.50 ± 0.84 | 39.95 ± 1.36 | 65.88 ± 0.78 | 2.0145 ± 0.0806 | 3.0874 ± 0.1419 | 1.8535 ± 0.0726 | pending |
| teacher_g | 517962 | 99.10 ± 0.03 | 98.98 ± 0.06 | 99.07 ± 0.07 | 99.07 ± 0.07 | 98.97 ± 0.05 | 99.39 ± 0.07 | 100.00 ± 0.00 | 99.30 ± 0.08 | 0.0094 ± 0.0006 | 0.0000 ± 0.0000 | 0.0108 ± 0.0007 | pending |
| teacher_n | 98682 | 99.04 ± 0.05 | 61.96 ± 0.69 | 99.25 ± 0.06 | 36.88 ± 1.22 | 63.86 ± 0.70 | 60.36 ± 0.72 | 36.88 ± 1.19 | 63.88 ± 0.70 | 2.0962 ± 0.0343 | 3.2332 ± 0.0817 | 1.9257 ± 0.0339 | pending |

consistency_on_correct: pending: computed after the study from saved checkpoints.

## 4. Teachers (validation set)

| Teacher | Parameters | Best epoch | Best val acc % | Calib. val acc % | τ | Val CE before | Val CE after |
|---|---|---|---|---|---|---|---|
| teacher_g_seed0 | 517962 | 13 | 98.63 | 98.63 | 0.7260 | 0.0484 | 0.0432 |
| teacher_g_seed1 | 517962 | 14 | 98.43 | 98.43 | 0.7486 | 0.0495 | 0.0452 |
| teacher_g_seed2 | 517962 | 14 | 98.58 | 98.58 | 0.7592 | 0.0478 | 0.0437 |
| teacher_g_seed3 | 517962 | 15 | 98.63 | 98.63 | 0.7625 | 0.0487 | 0.0447 |
| teacher_g_seed4 | 517962 | 15 | 98.62 | 98.62 | 0.7464 | 0.0471 | 0.0427 |
| teacher_n_w0.5_seed0 | 98682 | 15 | 98.85 | 98.85 | 0.7724 | 0.0378 | 0.0347 |
| teacher_n_w1_seed0 | 390890 | 13 | 98.95 | 98.95 | 0.7395 | 0.0323 | 0.0287 |
| teacher_n_w2_seed0 | 1555914 | 14 | 99.12 | 99.12 | 0.7556 | 0.0287 | 0.0257 |
| teacher_n_w0.5_seed1 | 98682 | 15 | 98.87 | 98.87 | 0.7864 | 0.0388 | 0.0360 |
| teacher_n_w0.5_seed2 | 98682 | 15 | 98.93 | 98.93 | 0.7548 | 0.0367 | 0.0332 |
| teacher_n_w0.5_seed3 | 98682 | 15 | 98.93 | 98.93 | 0.7842 | 0.0382 | 0.0354 |
| teacher_n_w0.5_seed4 | 98682 | 14 | 98.95 | 98.95 | 0.7537 | 0.0374 | 0.0339 |

5-seed mean best val accuracy: G 98.58%, N (w=0.5) 98.91%; gap G − N = -0.33 points vs. limit 0.3 → **exceeds limit (limitation)**.

Width screen (seed 0; teacher G 98.63%):

| w | Best val acc % | |Δ| points |  |
|---|---|---|---|
| 0.5 | 98.85 | 0.22 | chosen |
| 1 | 98.95 | 0.32 |  |
| 2 | 99.12 | 0.48 |  |

## 5. Teacher mechanism check (§5.1, validation set, calibrated teachers)

Mean ± SD over 5 seeds. Consistency in %, KL in nats. Per-teacher values in mechanism.csv.

| Teacher | Support | Subset | Measure | Mean ± SD |
|---|---|---|---|---|
| teacher_g | on_support | all_classes | invariance_kl | 0.0088 ± 0.0006 |
| teacher_g | on_support | all_classes | consistency | 99.26 ± 0.12 |
| teacher_g | on_support | without_6_9 | invariance_kl | 0.0070 ± 0.0006 |
| teacher_g | on_support | without_6_9 | consistency | 99.43 ± 0.07 |
| teacher_g | off_support | all_classes | invariance_kl | 0.0108 ± 0.0007 |
| teacher_g | off_support | all_classes | consistency | 99.19 ± 0.07 |
| teacher_g | off_support | without_6_9 | invariance_kl | 0.0088 ± 0.0006 |
| teacher_g | off_support | without_6_9 | consistency | 99.39 ± 0.07 |
| teacher_n (w=0.5) | on_support | all_classes | invariance_kl | 0.0241 ± 0.0017 |
| teacher_n (w=0.5) | on_support | all_classes | consistency | 99.13 ± 0.09 |
| teacher_n (w=0.5) | on_support | without_6_9 | invariance_kl | 0.0234 ± 0.0019 |
| teacher_n (w=0.5) | on_support | without_6_9 | consistency | 99.15 ± 0.09 |
| teacher_n (w=0.5) | off_support | all_classes | invariance_kl | 3.1152 ± 0.0749 |
| teacher_n (w=0.5) | off_support | all_classes | consistency | 57.09 ± 0.49 |
| teacher_n (w=0.5) | off_support | without_6_9 | invariance_kl | 2.5764 ± 0.0627 |
| teacher_n (w=0.5) | off_support | without_6_9 | consistency | 61.35 ± 0.58 |

## 6. Fraction of the teacher − A0 gap closed (all classes, raw logits)

(m_S − m_A0)/(m_T − m_A0), reported only if the 95% t-interval of the per-seed teacher − A0 difference excludes 0 (Deviations 2026-12-06).

| Arm | Teacher | Metric | Teacher − A0 [95% CI] | Fraction closed |
|---|---|---|---|---|
| A2 | teacher_g | in_dist_accuracy | -0.38 [-0.46, -0.30] | 0.01 |
| A2 | teacher_g | rotated_accuracy.mean | 40.62 [39.90, 41.33] | 0.57 |
| A2 | teacher_g | invariance_kl.mean | -2.4637 [-2.5022, -2.4253] | 0.80 |
| A2 | teacher_g | consistency.mean | 42.94 [42.13, 43.76] | 0.57 |
| A3 | teacher_n | in_dist_accuracy | -0.15 [-0.23, -0.08] | 1.17 |
| A3 | teacher_n | rotated_accuracy.mean | -0.60 [-1.49, 0.29] | not reported |
| A3 | teacher_n | invariance_kl.mean | 0.1105 [0.0462, 0.1748] | 6.36 |
| A3 | teacher_n | consistency.mean | -0.61 [-1.54, 0.32] | not reported |
| A4 | teacher_g | in_dist_accuracy | -0.38 [-0.46, -0.30] | 4.34 |
| A4 | teacher_g | rotated_accuracy.mean | 40.62 [39.90, 41.33] | 0.97 |
| A4 | teacher_g | invariance_kl.mean | -2.4637 [-2.5022, -2.4253] | 0.99 |
| A4 | teacher_g | consistency.mean | 42.94 [42.13, 43.76] | 0.98 |
| A5 | teacher_n | in_dist_accuracy | -0.15 [-0.23, -0.08] | 1.32 |
| A5 | teacher_n | rotated_accuracy.mean | -0.60 [-1.49, 0.29] | not reported |
| A5 | teacher_n | invariance_kl.mean | 0.1105 [0.0462, 0.1748] | 0.61 |
| A5 | teacher_n | consistency.mean | -0.61 [-1.54, 0.32] | not reported |

## Figures

![Learning curves](figures/learning_curves.png)

![Rotated accuracy and consistency vs angle](figures/rotated_vs_angle.png)
