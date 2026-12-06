# Protocol: does distillation from a G-CNN transfer rotation invariance?

Status: v0.4, pilot study with a fixed compute budget of about 5 GPU hours.
Tag `protocol-v1` before the first run listed in §11.
After the tag, every change goes in "Deviations" at the end, with date and reason.

This is a reduced version of the full design, chosen to fit one day. Differences from
the full design are listed in §14. All hyperparameters are fixed before any run, so
no selection is made on any result.

## 1. Question and hypotheses

Question: when a standard CNN is distilled from a rotation-invariant G-CNN, does the
student become more rotation-invariant? And does this depend on which rotations the
student sees during distillation?

Background: the distillation loss compares teacher and student only on the inputs used
for distillation. A teacher's behaviour at angles outside those inputs never enters the
loss. The design therefore varies two factors: the teacher (invariant or not) and the
distillation inputs (training range or full rotation orbit).

- H1 (accuracy transfer): KD from teacher G raises in-distribution accuracy over the
  CE-only student (A2 − A0).
- H2 (invariance transfer from in-range inputs): KD from teacher G raises invariance
  over KD from the matched teacher N, when both distil on [-30°, 30°] (A2 − A3).
- H3 (teacher beyond augmentation): on full-orbit inputs, KD from teacher G
  raises invariance over plain CE training on the same inputs (A4 − A1).
- H4 (interaction): the teacher effect on invariance is larger with full-orbit
  inputs than with in-range inputs: (A4 − A5) − (A2 − A3) > 0.

Prediction, stated before any run: H2 is small, especially at exact angles, because both
teachers behave similarly on [-30°, 30°] inputs (checked in §5.1). A null H2 with a
positive H4 would mean that KD transfers invariance only through the inputs it sees.

Known limit: on full-orbit inputs, a teacher's invariance and its accuracy on rotated
images cannot be separated, because the labels do not change under rotation. A4 − A5
therefore mixes "invariant targets" with "correct targets". H3 is the cleaner contrast
for the teacher's added value.

## 2. Data

- MNIST. Train/val: 90/10 split of the official training set, split seed 0, stored in
  `splits/mnist_split_seed0.json`. Test: the official test set.
- Training images: rotated by an angle drawn uniformly from [-30°, 30°], drawn again at
  every access. Arms A1, A4 and A5 use [-180°, 180°] instead. Nothing else changes for
  these arms.
- Validation images: one fixed angle per image from U[-30°, 30°], seed 1. The same for
  every arm.
- In-distribution test images: one fixed angle per image from U[-30°, 30°], seed 2.
- Rotated test sets: the full test set at θ_k = 15°·k, k = 0..23.
- Rotation is applied to the raw [0, 1] image (background 0), then the image is
  normalised (mean 0.1307, std 0.3081). Multiples of 90° use `torch.rot90` (exact);
  other angles use bilinear interpolation.
- 6 and 9 differ by a 180° rotation, so an invariant classifier cannot separate them.
  Every metric is also reported with classes 6 and 9 removed.

## 3. Models

All convolutions are 3×3, padding 1, without bias (each is followed by batch norm).
Input 1×28×28. Parameter counts are reported for every model.

- **Teacher G:** escnn, group C8. Four blocks of R2Conv → InnerBatchNorm → ReLU with
  16, 32, 64, 128 regular fields; 2×2 pointwise max pooling after blocks 2 and 3;
  group pooling; global average pooling; linear 128 → 10. 517,962 parameters.
  Its logits are exactly invariant to multiples of 90° (up to float32 round-off).
  Invariance at other angles is approximate and is measured (§7), not assumed.
- **Student S:** four blocks of Conv2d → BatchNorm2d → ReLU with 32, 64, 128, 256
  channels; 2×2 max pooling after blocks 2 and 3; global average pooling;
  dropout 0.5; linear 256 → 10. 390,890 parameters.
- **Teacher N:** the student's architecture, including dropout, with all channel widths
  multiplied by a factor w (rounded to whole channels). Only w differs from the student.

### 3.1 Matching teacher N to teacher G in accuracy

- Candidates: w ∈ {0.5, 1, 2}, each trained with seed 0.
- Chosen: the w whose best validation accuracy is closest to that of teacher G, seed 0.
- The chosen w is then trained with seeds 0–4. The 5-seed mean validation accuracies
  of both teachers and their difference are reported. A difference above 0.3
  percentage points is reported as a limitation, not corrected.
- This rule is applied by the run script, without manual choice.

### 3.2 Matching teacher calibration

- For each trained teacher (each seed), fit one scalar temperature τ > 0 that minimises
  cross-entropy on the validation set. The teacher's logits are divided by τ before
  they are used for distillation.
- Report, for every teacher: validation accuracy, validation cross-entropy before and
  after scaling, and τ.
- Division by τ does not change any argmax, so teacher accuracy is unchanged.

## 4. Arms

| Arm | Training loss | Teacher | Training / distillation angles |
|-----|---------------|---------|--------------------------------|
| A0 | CE | none | [-30°, 30°] |
| A1 | CE | none | [-180°, 180°] |
| A2 | KD | G | [-30°, 30°] |
| A3 | KD | N | [-30°, 30°] |
| A4 | KD | G | [-180°, 180°] |
| A5 | KD | N | [-180°, 180°] |

KD loss, with calibrated teacher logits z_t / τ, KD temperature T, weight α, and
softmax p^T = softmax(z / T):

    L = α · T² · KL(p_teacher^T ‖ p_student^T) + (1 − α) · CE(y, softmax(z_student))

The KL term uses `reduction="batchmean"`. The teacher is frozen, in eval mode, and runs
under `no_grad`. The student is built before the teacher is loaded, so for a given seed
every arm starts from the same student weights and sees the same data order.

## 5. Training

- SGD, learning rate 0.05, momentum 0.9, weight decay 5e-4, no gradient clipping,
  cosine schedule to 0 over 15 epochs, stepped once per epoch. The same for every model. Training batch 128, validation batch 128, evaluation batch 250.
- At least one DataLoader worker, with a seeded generator, so the training angles and
  the data order depend only on the seed.
- The checkpoint kept from each run is the epoch with the best validation accuracy.

### 5.1 Teacher mechanism check

Before any student is trained, measure how invariant each calibrated teacher is on the
inputs that A2 and A3 distil on:

- For each validation image, two angles θ_a and θ_b drawn independently from
  U[-30°, 30°] with seed 4.
- On-support invariance KL: mean over validation images of
  KL(softmax f(R_θa x) ‖ softmax f(R_θb x)), and the matching consistency.
- The same quantities with θ_b drawn from U[-180°, 180°] (off-support), for comparison.

This uses validation data only and selects nothing. Its purpose is to state, before the
student results exist, how much invariance information the A2 and A3 teachers can pass on.

## 6. Hyperparameters

All hyperparameters are fixed before any run and are the same for every arm:
learning rate 0.05, no clipping, 15 epochs (§5), and for all KD arms T = 4, α = 0.9.
No grid search is run. The values are not tuned for any model; this is a limitation
(§14), but it means no choice depends on any result.

## 7. Metrics

For a classifier f with prediction c(x) = argmax f(x) and rotation R_θ:

- Consistency (secondary): mean over test images and over the 23 non-zero angles of
  1[c(R_θ x) = c(x)]. Reported overall, for the exact angles {90°, 180°, 270°} and
  for the other 20 angles.
- Invariance KL (primary for H2–H4): mean over test images and the 23 non-zero angles
  of KL(softmax f(x) ‖ softmax f(R_θ x)), computed in float64, with the same three
  groupings. It compares whole output distributions, so it depends less on accuracy
  than consistency does.
- Secondary, consistency on correct images: consistency restricted to test images that
  the model classifies correctly at 0°.
- Rotated accuracy: at each of the 24 angles, its mean over the 24 angles, at 0° alone,
  over the exact angles, and over the other 20 angles.
- In-distribution test accuracy.

The 0° angle is excluded from consistency and KL, because both are trivially perfect
there.

## 8. Seeds, numerics and statistics

- Seeds 0–4. For each seed: teachers G and N, then every student arm. Student arm s
  uses the teachers of seed s.
- All runs use `torch.use_deterministic_algorithms(True)` (measured cost 5–9% per step)
  and IEEE float32 everywhere, with TF32 off (measured cost 13–23% per step). With these
  settings a rerun gives bit-identical results.
- Primary tests, each as the mean of per-seed paired differences with a 95% t-interval.
  One metric per hypothesis, so there are four tests:

  | Hypothesis | Contrast | Primary metric |
  |------------|----------|----------------|
  | H1 | A2 − A0 | in-distribution accuracy |
  | H2 | A2 − A3 | invariance KL (all 23 angles) |
  | H3 | A4 − A1 | invariance KL (all 23 angles) |
  | H4 | (A4 − A5) − (A2 − A3) | invariance KL (all 23 angles) |

  Holm correction over these four tests. With n = 5, power is low, and this is stated
  with every result. KL differences are reported with the sign chosen so that a
  positive value means "more invariant". Consistency is reported for the same
  contrasts as a secondary metric, with intervals but without tests.
- The fraction of the teacher–A0 gap closed by a student, (m_S − m_A0)/(m_T − m_A0),
  is reported only when the teacher–A0 difference is clearly larger than its spread
  across seeds. It is computed only in `scripts/make_tables.py`.

## 9. Sanity gates

All five passed before `protocol-v1`:

1. Rotation grid: upright at 0°, counter-clockwise, black background.
2. Teacher G: rot90 logit error below 1e-4 (measured 2.4e-7), with a mirror control
   that is clearly larger.
3. Every model memorises 256 fixed training images.
4. Loading the test set during training raises an error.
5. A 1-epoch run of every arm produces a valid result file.

Arms A4 and A5, teacher calibration and the run script are new code. Before the tag,
a 1-epoch smoke run of A4 and A5 must produce valid result files, and a test must show
that τ = 1 leaves the KD loss unchanged.

## 10. Outputs

- One JSON per run in `results/raw/`: config, git commit, seed, metrics, wall time,
  peak memory, library versions and precision settings. Teacher files also record τ
  and validation cross-entropy before and after scaling.
- Main runs refuse to start if the git tree has uncommitted changes.
- Every table and figure is produced by `scripts/make_tables.py` from `results/raw/`.
- Not committed: datasets, checkpoints, smoke results.

## 11. Order of runs

All steps are run by one script, which skips runs whose result file already exists.

1. Teacher G, seeds 0–4.
2. Teacher N width screen (§3.1): w ∈ {0.5, 1, 2}, seed 0.
3. Chosen teacher N, seeds 1–4 (seed 0 is reused from step 2).
4. Teacher calibration (§3.2) and mechanism check (§5.1) for all teachers.
5. A0–A5, seeds 0–4.
6. `scripts/make_tables.py`.

Estimated GPU time: about 4–5 hours.

## 12. Claims allowed

- H1–H4 are each reported as supported, not supported or inconclusive, with the
  interval that decides it.
- Only output-level invariance is measured. The student has no defined group action on
  its features, so no claim is made about equivariance of its internal representations.
- Teacher G and teacher N also differ in architecture family. This is not controlled
  and is stated as a limitation.

## 13. Future work

- A teacher pair built from the same network: teacher N, and teacher N made invariant
  by canonicalization (an equivariant module rotates each input to a canonical
  orientation before N sees it). On [-30°, 30°] inputs, both would give nearly the
  same outputs; at large angles they would differ. This would remove the
  architecture-family difference.

## 14. Differences from the full design

- 15 instead of 30 epochs. Learning curves are reported, so it is visible whether the
  models had converged.
- No hyperparameter search: fixed values for all arms (§6).
- Teacher N width screen with three candidates and one seed (§3.1).
- Four primary tests instead of seven.

A follow-up with the full design is planned and would be a separate protocol.

## Deviations

- 2026-12-06: protocol-v1 was tagged before the §9 smoke gate for A4, A5 and teacher
  calibration. The gate was run and passed after the tag and before any study run.
  No decision changed.
- 2026-12-06, before any student result existed: clarification of §8 and §12.
  Gap-closed fraction is reported only if the 95% t-interval of the per-seed
  teacher − A0 difference excludes 0. Verdicts: "supported" if Holm-adjusted
  p < 0.05 and the mean difference is positive; "contradicted" if Holm-adjusted
  p < 0.05 and negative; otherwise "inconclusive".
- 2026-12-06: run records store the git commit and dirty flag read when each record
  was written, not when the study started. The whole study ran as one process from
  commit b121623. Records name later commits (6068d7c, d30f949), and teacher_g_seed1
  is marked dirty because analysis scripts were edited during that run.
  `git diff b121623 6068d7c -- src/ scripts/run_study.py` is empty, so the code that
  ran is identical.
- 2026-12-06: the secondary metric "consistency on correct images" (§7) was not
  implemented before the runs and is not reported in this version.
