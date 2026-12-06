"""scripts/make_tables.py on a small fake results folder with hand-set values (CPU only)."""

import importlib.util
import json
import math
import statistics
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_make_tables():
    spec = importlib.util.spec_from_file_location("make_tables", REPO_ROOT / "scripts" / "make_tables.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


make_tables = load_make_tables()

SEED_NOISE = (0.0, 0.002, -0.001, 0.003, 0.001)
ANGLES = [15.0 * k for k in range(24)]
CHOSEN_WIDTH = 1.0
SCREEN_WIDTHS = (0.5, 1.0, 2.0)


def per_seed(base, scale=1.0):
    return [base + scale * noise for noise in SEED_NOISE]


TEACHER_N_ACCURACY_OFFSETS = (0.01, -0.01, 0.02, -0.02, 0.0)

# Per model: per-seed in-distribution accuracy, invariance KL (raw) and consistency.
VALUES = {
    "A0": {"acc": per_seed(0.95), "kl": per_seed(0.50), "cons": per_seed(0.70)},
    "A1": {"acc": per_seed(0.94), "kl": per_seed(0.20, 2), "cons": per_seed(0.85)},
    "A2": {"acc": per_seed(0.97, 1.5), "kl": per_seed(0.30, 1.5), "cons": per_seed(0.75)},
    "A3": {"acc": per_seed(0.96), "kl": per_seed(0.45, 3), "cons": per_seed(0.72, 2)},
    "A4": {"acc": per_seed(0.96), "kl": per_seed(0.10), "cons": per_seed(0.92)},
    "A5": {"acc": per_seed(0.95), "kl": per_seed(0.25, 2), "cons": per_seed(0.80)},
    "teacher_g": {"acc": per_seed(0.99, 2), "kl": per_seed(0.10, 2), "cons": per_seed(0.95)},
    "teacher_n": {
        "acc": [a + d for a, d in zip(per_seed(0.95), TEACHER_N_ACCURACY_OFFSETS)],
        "kl": per_seed(0.60),
        "cons": per_seed(0.65),
    },
}
CALIBRATED_TEACHER_G_KL = per_seed(0.30, 2)


def subset_metrics(acc, kl, cons, with_consistency_on_correct):
    rotated = [angle for angle in ANGLES if angle]
    metrics = {
        "in_dist_accuracy": acc,
        "rotated_accuracy": {
            "per_angle": {str(angle): acc - angle / 3600 for angle in ANGLES},
            "mean": acc - 0.05,
            "at_0": acc,
            "exact": acc - 0.1,
            "other": acc - 0.04,
        },
        "consistency": {
            "per_angle": {str(angle): cons for angle in rotated},
            "mean": cons,
            "exact": cons - 0.05,
            "other": cons + 0.01,
        },
        "invariance_kl": {
            "per_angle": {str(angle): kl for angle in rotated},
            "mean": kl,
            "exact": 2 * kl,
            "other": 0.9 * kl,
        },
    }
    if with_consistency_on_correct:
        metrics["consistency_on_correct"] = {"mean": cons + 0.02, "exact": cons, "other": cons + 0.03}
    return metrics


def evaluation(acc, kl, cons, with_consistency_on_correct):
    return {
        "metrics": {
            "all_classes": subset_metrics(acc, kl, cons, with_consistency_on_correct),
            "without_6_9": subset_metrics(acc + 0.005, 0.9 * kl, cons + 0.01, with_consistency_on_correct),
        }
    }


def fake_record(arm, seed, acc, kl, cons, with_consistency_on_correct, width=1.0, calibrated_kl=None):
    record = {
        "arm": arm,
        "seed": seed,
        "config": {"width": width, "epochs": 3},
        "git": {"commit": "abc123", "dirty": False},
        "parameter_count": 1000,
        "training": {
            "val_accuracy": [acc - 0.05, acc - 0.01, acc],
            "best_epoch": 3,
            "best_val_accuracy": acc,
        },
        "evaluation": evaluation(acc, kl, cons, with_consistency_on_correct),
    }
    if arm.startswith("teacher"):
        record["calibration"] = {"tau": 1.1, "val_accuracy": acc, "val_ce_before": 0.2, "val_ce_after": 0.18}
        record["evaluation_calibrated"] = evaluation(
            acc, kl if calibrated_kl is None else calibrated_kl, cons, with_consistency_on_correct
        )
    return record


def mechanism_entry(model, width, seed):
    pair = {"invariance_kl": 0.05 + 0.01 * seed, "consistency": 0.9 - 0.01 * seed}
    return {
        "model": model,
        "width": width,
        "seed": seed,
        "tau": 1.1,
        "on_support": {"all_classes": pair, "without_6_9": pair},
        "off_support": {"all_classes": pair, "without_6_9": pair},
    }


def write(path, content):
    path.write_text(json.dumps(content))


def write_fake_study(raw_dir, with_consistency_on_correct=False):
    raw_dir.mkdir(parents=True, exist_ok=True)

    def model_record(model, seed, **kwargs):
        values = VALUES[model]
        return fake_record(
            model, seed, values["acc"][seed], values["kl"][seed], values["cons"][seed],
            with_consistency_on_correct, **kwargs,
        )

    for arm in make_tables.ARMS:
        for seed in make_tables.SEEDS:
            write(raw_dir / f"{arm}_seed{seed}.json", model_record(arm, seed))
    for seed in make_tables.SEEDS:
        write(
            raw_dir / f"teacher_g_seed{seed}.json",
            model_record("teacher_g", seed, calibrated_kl=CALIBRATED_TEACHER_G_KL[seed]),
        )
        write(
            raw_dir / f"teacher_n_w{CHOSEN_WIDTH:g}_seed{seed}.json",
            model_record("teacher_n", seed, width=CHOSEN_WIDTH),
        )
    for width in SCREEN_WIDTHS:
        if width != CHOSEN_WIDTH:
            record = fake_record("teacher_n", 0, 0.9, 0.7, 0.6, with_consistency_on_correct, width=width)
            write(raw_dir / f"teacher_n_w{width:g}_seed0.json", record)

    teacher_g_accuracy = VALUES["teacher_g"]["acc"][0]
    screen_accuracy = {0.5: 0.9, 1.0: VALUES["teacher_n"]["acc"][0], 2.0: 0.9}
    write(
        raw_dir / "teacher_n_choice.json",
        {
            "seed": 0,
            "teacher_g_best_val_accuracy": teacher_g_accuracy,
            "candidates": [
                {"width": w, "best_val_accuracy": a, "abs_difference": abs(a - teacher_g_accuracy)}
                for w, a in screen_accuracy.items()
            ],
            "chosen_width": CHOSEN_WIDTH,
        },
    )
    teachers = {f"teacher_g_seed{s}": mechanism_entry("teacher_g", 1.0, s) for s in make_tables.SEEDS}
    teachers.update({f"teacher_n_w{w:g}_seed0": mechanism_entry("teacher_n", w, 0) for w in SCREEN_WIDTHS})
    teachers.update(
        {f"teacher_n_w{CHOSEN_WIDTH:g}_seed{s}": mechanism_entry("teacher_n", CHOSEN_WIDTH, s) for s in range(1, 5)}
    )
    write(raw_dir / "mechanism.json", {"angle_seed": 4, "teachers": teachers})
    return raw_dir


@pytest.fixture
def study(tmp_path):
    return make_tables.load_study(write_fake_study(tmp_path / "raw"))


def row_for(rows, **match):
    found = [row for row in rows if all(row[key] == value for key, value in match.items())]
    assert len(found) == 1, match
    return found[0]


# Statistics


def test_t_interval_matches_hand_computation():
    mean, sd, low, high = make_tables.t_interval([1, 2, 3, 4, 5])
    half_width = 2.7764451051977987 * math.sqrt(2.5) / math.sqrt(5)
    assert mean == 3
    assert sd == pytest.approx(math.sqrt(2.5))
    assert (low, high) == pytest.approx((3 - half_width, 3 + half_width))


def test_holm_adjusts_in_input_order_and_stays_monotone():
    assert make_tables.holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_holm_caps_at_one():
    assert make_tables.holm([0.5, 0.9]) == [1.0, 1.0]


@pytest.mark.parametrize(
    "mean, p_holm, expected",
    [
        (0.2, 0.01, "supported"),
        (-0.2, 0.01, "contradicted"),
        (0.2, 0.2, "inconclusive"),
        (-0.2, 0.2, "inconclusive"),
        (0.2, 0.05, "inconclusive"),
        (-0.2, 0.05, "inconclusive"),
    ],
)
def test_verdict_rule(mean, p_holm, expected):
    assert make_tables.verdict(mean, p_holm) == expected


# Contrasts


def expected_differences(weights, quantity, sign):
    return [
        sign * sum(weight * VALUES[arm][quantity][seed] for arm, weight in weights.items())
        for seed in make_tables.SEEDS
    ]


def test_h1_is_in_distribution_accuracy_a2_minus_a0(study):
    row = row_for(make_tables.primary_tests(study["models"]), hypothesis="H1")
    assert row["metric"] == "in_dist_accuracy"
    assert row["subset"] == "all_classes"
    assert row["mean"] == pytest.approx(statistics.fmean(expected_differences({"A2": 1, "A0": -1}, "acc", 1)))


@pytest.mark.parametrize(
    "hypothesis, weights",
    [
        ("H2", {"A2": 1, "A3": -1}),
        ("H3", {"A4": 1, "A1": -1}),
        ("H4", {"A4": 1, "A5": -1, "A2": -1, "A3": 1}),
    ],
)
def test_kl_contrasts_are_negated_so_positive_means_more_invariant(study, hypothesis, weights):
    row = row_for(make_tables.primary_tests(study["models"]), hypothesis=hypothesis)
    expected = expected_differences(weights, "kl", -1)
    assert row["metric"] == "invariance_kl.mean"
    assert [row[f"seed{s}"] for s in make_tables.SEEDS] == pytest.approx(expected)
    assert row["mean"] == pytest.approx(statistics.fmean(expected))


def test_lower_kl_for_the_g_student_gives_a_positive_h2_and_h3(study):
    rows = make_tables.primary_tests(study["models"])
    assert row_for(rows, hypothesis="H2")["mean"] > 0
    assert row_for(rows, hypothesis="H3")["mean"] > 0


def test_primary_rows_carry_holm_p_and_verdict(study):
    rows = make_tables.primary_tests(study["models"])
    assert [row["p_holm"] for row in rows] == pytest.approx(make_tables.holm([row["p"] for row in rows]))
    for row in rows:
        assert row["verdict"] == make_tables.verdict(row["mean"], row["p_holm"])


def test_consistency_contrasts_are_not_negated(study):
    rows = make_tables.secondary_contrasts(study["models"])
    row = row_for(rows, hypothesis="H2", subset="all_classes", metric="consistency.mean")
    assert row["mean"] == pytest.approx(statistics.fmean(expected_differences({"A2": 1, "A3": -1}, "cons", 1)))
    assert "p" not in row


# Arm summary and consistency on correct images


def test_arm_summary_mean_and_sd(study):
    rows = make_tables.arm_summary(study["models"])
    row = row_for(rows, model="A3", subset="all_classes", metric="in_dist_accuracy")
    assert row["mean"] == pytest.approx(statistics.fmean(VALUES["A3"]["acc"]))
    assert row["sd"] == pytest.approx(statistics.stdev(VALUES["A3"]["acc"]))
    assert row["n"] == 5


def test_missing_consistency_on_correct_is_pending(study):
    summary = make_tables.arm_summary(study["models"])
    assert row_for(summary, model="A0", subset="all_classes", metric="consistency_on_correct.mean")["note"] == (
        make_tables.PENDING
    )
    secondary = make_tables.secondary_contrasts(study["models"])
    assert row_for(secondary, hypothesis="H2", subset="all_classes", metric="consistency_on_correct.mean")[
        "note"
    ] == make_tables.PENDING


def test_present_consistency_on_correct_is_reported(tmp_path):
    study = make_tables.load_study(write_fake_study(tmp_path / "raw", with_consistency_on_correct=True))
    row = row_for(
        make_tables.arm_summary(study["models"]),
        model="A0", subset="all_classes", metric="consistency_on_correct.mean",
    )
    assert row["note"] == ""
    assert row["mean"] == pytest.approx(statistics.fmean(VALUES["A0"]["cons"]) + 0.02)


# Teachers


def best_val_records(accuracies):
    return [{"training": {"best_val_accuracy": a}} for a in accuracies]


def test_teacher_gap_within_limit():
    models = {"teacher_g": best_val_records([0.990] * 5), "teacher_n": best_val_records([0.988] * 5)}
    gap = make_tables.teacher_gap(models, 1.0)
    assert gap["gap_points"] == pytest.approx(0.2)
    assert gap["status"] == "within limit"


def test_teacher_gap_exceeding_limit_is_a_limitation():
    models = {"teacher_g": best_val_records([0.990] * 5), "teacher_n": best_val_records([0.985] * 5)}
    gap = make_tables.teacher_gap(models, 1.0)
    assert gap["gap_points"] == pytest.approx(0.5)
    assert gap["status"] == "exceeds limit (limitation)"


def test_teacher_table_lists_all_twelve_teachers_once(study):
    names = [row["name"] for row in make_tables.teacher_table(study)]
    assert len(names) == len(set(names)) == 12


# Gap closed


def test_gap_closed_fraction_when_teacher_gap_is_clear(study):
    rows = make_tables.gap_closed(study["models"])
    row = row_for(rows, arm="A2", teacher="teacher_g", metric="in_dist_accuracy")
    assert row["fraction_closed"] == pytest.approx(0.5)


def test_gap_closed_not_reported_when_interval_includes_zero(study):
    rows = make_tables.gap_closed(study["models"])
    row = row_for(rows, arm="A3", teacher="teacher_n", metric="in_dist_accuracy")
    assert row["teacher_minus_a0_ci_low"] < 0 < row["teacher_minus_a0_ci_high"]
    assert row["fraction_closed"] == "not reported"


def test_gap_closed_uses_raw_not_calibrated_teacher_kl(study):
    raw_kl = metric_values(study["models"]["teacher_g"], "evaluation")
    calibrated_kl = metric_values(study["models"]["teacher_g"], "evaluation_calibrated")
    assert raw_kl != pytest.approx(calibrated_kl)

    row = row_for(make_tables.gap_closed(study["models"]), arm="A2", teacher="teacher_g", metric="invariance_kl.mean")
    a0, a2 = VALUES["A0"]["kl"], VALUES["A2"]["kl"]
    expected = (statistics.fmean(a2) - statistics.fmean(a0)) / (statistics.fmean(raw_kl) - statistics.fmean(a0))
    calibrated = (statistics.fmean(a2) - statistics.fmean(a0)) / (statistics.fmean(calibrated_kl) - statistics.fmean(a0))
    assert row["fraction_closed"] == pytest.approx(expected) == pytest.approx(0.5)
    assert row["fraction_closed"] != pytest.approx(calibrated)


def metric_values(records, key):
    return [record[key]["metrics"]["all_classes"]["invariance_kl"]["mean"] for record in records]


# Loading and end to end


def test_missing_student_file_is_named(tmp_path):
    raw_dir = write_fake_study(tmp_path / "raw")
    (raw_dir / "A3_seed2.json").unlink()
    with pytest.raises(FileNotFoundError, match="A3_seed2"):
        make_tables.load_study(raw_dir)


def test_mismatched_record_is_rejected(tmp_path):
    raw_dir = write_fake_study(tmp_path / "raw")
    record = json.loads((raw_dir / "A1_seed3.json").read_text())
    record["arm"] = "A2"
    write(raw_dir / "A1_seed3.json", record)
    with pytest.raises(ValueError, match="A1_seed3"):
        make_tables.load_study(raw_dir)


def test_main_writes_every_table_and_figure(tmp_path):
    raw_dir = write_fake_study(tmp_path / "raw")
    out_dir = tmp_path / "tables"
    make_tables.main(raw_dir, out_dir)

    for name in (
        "arm_summary.csv",
        "rotated_accuracy_per_angle.csv",
        "primary_tests.csv",
        "secondary_contrasts.csv",
        "teachers.csv",
        "teacher_gap.csv",
        "mechanism.csv",
        "mechanism_summary.csv",
        "gap_closed.csv",
        "tables.md",
    ):
        assert (out_dir / name).stat().st_size > 0, name
    for name in ("learning_curves.png", "rotated_vs_angle.png"):
        assert (out_dir / "figures" / name).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", name
    tables = (out_dir / "tables.md").read_text()
    assert "pending" in tables
    assert "Verdict" in tables
