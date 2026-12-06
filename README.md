# Does distillation from a G-CNN make a CNN rotation-invariant?

Pre-registered pilot study on rotated MNIST. The protocol was frozen (git tag
`protocol-v1`) before any study run. Status: complete (5 seeds, 6 arms, 3.75 GPU hours).

**Main result.** A standard CNN distilled from a rotation-invariant G-CNN, using only
images rotated within ±30°, classified 75% of test digits correctly at 90°, 180° and
270°. The same CNN distilled from an accuracy-matched standard CNN teacher reached 31%.
Distillation transferred a large part of the teacher's invariance to rotations the
student never saw during training.

## Question

A group-equivariant CNN (G-CNN) is built so that rotating its input changes its
features in a predictable way. With group pooling at the end, its predictions do not
change at all when the input is rotated by a multiple of 90°. A standard CNN has no
such guarantee and has to learn it from data.

Knowledge distillation (KD) trains a student network to match the output
probabilities of a teacher network. This study asks two things:

1. If a standard CNN is distilled from a rotation-invariant G-CNN, does the student
   become more rotation-invariant?
2. Does this depend on which rotations the student sees during distillation?

## Why it matters

The two models have a similar number of parameters (G-CNN teacher: 517,962; CNN
student: 390,890), so this is not compression. The G-CNN is, however, much more
expensive to run: on the laptop GPU used here, one training epoch takes about 53 s
for the G-CNN and about 8 s for the CNN. If its invariance could be passed on to a
standard CNN, the cheaper model would inherit a useful inductive bias.

Earlier work on this question is mixed:

- Abnar, Dehghani and Zuidema (NeurIPS 2020), *Transferring Inductive Biases through
  Knowledge Distillation*, studied KD as a way to transfer the effect of inductive
  biases between architectures.
- Nix et al. (AISTATS 2022), *Can Functional Transfer Methods Capture Simple
  Inductive Biases?*, found that functional transfer methods, including KD, failed to
  transfer even shift equivariance.
- Odagiu et al. (NeurIPS 2024 workshop on Symmetry and Geometry in Neural
  Representations), *Knowledge Distillation for Teaching Symmetry Invariances*, found
  that KD failed to transfer invariances in their model pairs, and that data
  augmentation worked better.
- Ojha et al. (arXiv:2205.16004), *What Knowledge Gets Distilled in Knowledge
  Distillation?*, found that colour invariance did carry over to the student.

This study adds a controlled comparison: a teacher that is exactly invariant by
construction, a control teacher matched to it in accuracy and calibration, and a
second factor that varies which rotations the student sees during distillation.

## Origin: my M.Sc. thesis

This repository re-examines the distillation experiment from my M.Sc. thesis
(*Group Equivariant Convolutional Neural Networks for Image Classification:
Efficiency and Geometric Knowledge Transfer*, IASBS, 2025).

The thesis reported that the distilled student "retained about 98%" of the teacher's
performance, measured as student accuracy divided by teacher accuracy. That measure
is almost uninformative here: the student trained without distillation already
reached about 98% on the same ratio. Measured as the share of the teacher–baseline
accuracy gap that the student closed, the effect was 17.5% on CIFAR-10 and 28.8% on
RotatedMNIST. The thesis also claimed that rotational equivariance was transferred,
but never measured invariance directly.

This study is a new experiment, not a reproduction of the thesis. It measures
invariance directly and adds the controls the thesis did not have.

## Design

Full details are in [`docs/protocol.md`](docs/protocol.md).

**Models.**
Teacher G is a C8 G-CNN (escnn). Its predictions are exactly invariant to rotations
by multiples of 90°. Teacher N is a standard CNN with the student's architecture,
with its width chosen so that its validation accuracy matches teacher G's. Both
teachers are calibrated with a temperature fitted on validation data, so that their
output probabilities are equally reliable. The student is a standard 4-block CNN.

**Arms.** All students have the same architecture, initialisation and data order for
a given seed. Only the loss, the teacher and the training angles differ.

| Arm | Loss | Teacher | Training angles |
|-----|------|---------|-----------------|
| A0 | cross-entropy | none | ±30° |
| A1 | cross-entropy | none | ±180° |
| A2 | KD | G | ±30° |
| A3 | KD | N | ±30° |
| A4 | KD | G | ±180° |
| A5 | KD | N | ±180° |

The KD loss only compares teacher and student on the images used for training. With
±30° images, a teacher's behaviour at 90° never enters the loss. The ±180° arms
test what happens when it does.

**Hypotheses.**

- H1: KD from G improves in-distribution accuracy over plain training (A2 vs A0).
- H2: with ±30° training images, KD from G makes the student more invariant than KD
  from N (A2 vs A3).
- H3: with ±180° training images, KD from G makes the student more invariant than
  plain training on the same images (A4 vs A1).
- H4: the teacher's effect on invariance is larger with ±180° images than with ±30°
  images (A4 − A5 vs A2 − A3).

The protocol states the prediction before any run: H2 is small, because both teachers
behave similarly on ±30° images. A separate check measures this directly on the
teachers before any student is trained.

**Metrics.** Each model is tested on the MNIST test set rotated to 24 angles
(every 15°). Rotation consistency is how often the prediction at an angle matches the
prediction at 0°. Invariance KL compares the full output distributions at an angle and
at 0°. Accuracy is reported per angle and on test images rotated within ±30°.

**Statistics.** 5 seeds per arm. Each hypothesis is tested on per-seed paired
differences, with 95% t-intervals and a Holm correction over the four tests.

**Reproducibility.** All runs use deterministic algorithms and IEEE float32 (TF32
off). Rerunning a configuration gives bit-identical results. Every result file
records the git commit, library versions and precision settings.

## Results

All numbers are means over 5 seeds on the MNIST test set. Full tables, with standard
deviations and the results without classes 6 and 9, are in
[`results/tables/tables.md`](results/tables/tables.md).

| Model | Accuracy, ±30° test | Rotated accuracy, mean of 24 angles | Rotated accuracy at 90°, 180°, 270° | Invariance KL (lower = more invariant) |
|---|---|---|---|---|
| A0: CE, ±30° | 99.14% | 58.0% | 31.7% | 2.48 |
| A1: CE, ±180° | 96.92% | 96.7% | 96.5% | 0.036 |
| A2: KD from G, ±30° | 99.13% | 81.2% | 74.8% | 0.49 |
| A3: KD from N, ±30° | 98.96% | 56.8% | 30.6% | 3.18 |
| A4: KD from G, ±180° | 97.49% | 97.3% | 97.4% | 0.027 |
| A5: KD from N, ±180° | 98.93% | 59.2% | 33.9% | 2.54 |
| Teacher G | 98.76% | 98.6% | 98.8% | 0.011 |
| Teacher N (w = 0.5) | 98.98% | 57.4% | 31.1% | 2.59 |

![Rotated accuracy and consistency vs angle](results/tables/figures/rotated_vs_angle.png)

**Pre-registered tests** (paired over seeds, 95% t-intervals, Holm correction over four
tests; for KL, positive = more invariant):

| Hypothesis | Contrast | Metric | Mean difference [95% CI] | Holm p | Verdict |
|---|---|---|---|---|---|
| H1 | A2 − A0 | accuracy, ±30° test | −0.00 [−0.10, 0.10] points | 0.96 | inconclusive |
| H2 | A2 − A3 | invariance KL | 2.69 [2.58, 2.79] | 8.1e-7 | supported |
| H3 | A4 − A1 | invariance KL | 0.009 [0.005, 0.014] | 0.009 | supported |
| H4 | (A4 − A5) − (A2 − A3) | invariance KL | −0.17 [−0.21, −0.13] | 0.0006 | contradicted |

What these results show:

- **H2: invariance transferred from in-range images.** With training images rotated
  only within ±30°, distillation from teacher G raised rotated accuracy from 57% (A3)
  to 81% (A2), and from 31% to 75% at the exact quarter turns. The effect remains
  without classes 6 and 9 (KL difference 2.17 [2.09, 2.24]). The student closed 57% of
  the gap between A0 and teacher G in rotated accuracy, and 80% in invariance KL.
- **The pre-registered prediction was wrong.** The protocol predicted a small H2,
  because both teachers behave almost identically on ±30° images: their consistency
  there is 99.3% (G) and 99.1% (N). The student learned invariance anyway. So the
  teacher's output probabilities on in-range images carry information about rotations
  outside that range, which the on-support check did not capture. This study does not
  test how. One possible explanation is that G's probabilities over the ten classes
  reflect its rotation-invariant features, and matching them pushes the student toward
  similar features. This result differs from Nix et al. and Odagiu et al., who found
  that distillation did not transfer invariance in their settings.
- **H3: small added value over augmentation.** When the student sees all rotations,
  teacher G adds little: rotated accuracy 97.3% (A4) versus 96.7% (A1).
- **The teacher can override the data.** Distillation from the non-invariant teacher N
  on fully rotated images (A5) gave 59% rotated accuracy, versus 97% for plain training
  on the same images (A1). With α = 0.9, 90% of the loss follows the teacher, and the
  student copied the teacher's lack of invariance.
- **H4: the verdict depends on the metric.** By the pre-registered rule, H4 is
  contradicted on invariance KL. On consistency, the same contrast is +15.1 points
  [14.8, 15.4], in the opposite direction. The KL contrast is dominated by the two
  non-invariant arms (A3: 3.18, A5: 2.54), because KL grows without bound for
  confident wrong predictions. KL was chosen as primary because it depends less on
  accuracy; this result shows its weakness for strongly non-invariant models.
- **H1: no accuracy gain.** Teacher G is itself slightly less accurate on ±30° test
  images (98.76%) than the plain student (99.14%). Part of the difference comes from
  6 and 9, which an invariant model cannot separate by orientation.

**Teachers.** Teacher N's width was chosen automatically (w = 0.5, 98,682 parameters).
Its 5-seed mean validation accuracy was 0.33 points above teacher G's, just outside the
pre-registered tolerance of 0.3 points. A more accurate control teacher would, if
anything, favour A3, so this cannot explain the H2 result. Calibration temperatures were
similar for both teachers (τ between 0.73 and 0.79).

## Limitations

- This is a pilot: 15 epochs per run and no hyperparameter search. All
  hyperparameters were fixed before any run and are the same for every arm.
- 5 seeds give low statistical power. "Inconclusive" means an effect was not
  detected, not that it is absent.
- Teacher G and teacher N also differ in architecture family. This is not controlled.
- Only MNIST is used.
- Teacher N's validation accuracy was 0.33 points above teacher G's, outside the
  0.3-point tolerance.
- The two arms trained on all rotations (A1, A4) were still improving at epoch 15, so
  H3 compares models that had not fully converged.
- The secondary metric "consistency on correct images" (protocol §7) was not computed.
- Only the invariance of the outputs is measured. Nothing is claimed about the
  student's internal features.
- Teacher G is exactly invariant only to multiples of 90°. Other angles use
  interpolation, and its invariance there is measured, not assumed.
- 6 and 9 differ by a 180° rotation, so every metric is also reported without these
  two classes.

## Reproduce

Tested on Ubuntu with Python 3.12 and an RTX 3050 Ti Laptop GPU (4 GB). The full study
took 3.75 hours.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy cython
pip install --no-build-isolation lie-learn
pip install -r requirements.txt
pip install --no-build-isolation --no-deps -e .
python -m pytest -q
python scripts/run_study.py
python scripts/make_tables.py
```

escnn depends on `py3nj`, which needs a Fortran compiler (`sudo apt install gfortran`).
`lie-learn` needs numpy and Cython installed before it is built, hence the two extra
lines.

Tables and figures are written to `results/tables/`.

## Repository layout

```
docs/protocol.md        pre-registered protocol, with a Deviations log
src/equidistill/        data, models, training, evaluation, calibration
scripts/run_study.py    runs the whole study in the order fixed by the protocol
scripts/make_tables.py  produces every table and figure from results/raw/
results/raw/            one JSON file per run
tests/                  unit tests and sanity gates
```
