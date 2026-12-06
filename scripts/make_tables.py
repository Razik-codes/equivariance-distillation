"""Every table and figure of the pilot study, from results/raw/ (docs/protocol.md §8, §10).

Reads only the JSON records; never imports torch, so it runs on CPU in seconds.
Outputs go to results/tables/ (CSV at full precision, tables.md for reading) and
results/tables/figures/.

Sign convention: every contrast is reported so that a positive value means "more accurate"
(accuracy) or "more invariant" (consistency, invariance KL; KL differences are negated).
Teacher-vs-student comparisons use the raw ``evaluation`` of both: students are never
calibrated and invariance KL depends on tau.
Verdicts and the gap-closed rule follow the 2026-12-06 entry under Deviations.
"""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy import stats  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(5)
SCREEN_SEED = 0
ARMS = ("A0", "A1", "A2", "A3", "A4", "A5")
SUBSETS = ("all_classes", "without_6_9")
CONFIDENCE = 0.95
SIGNIFICANCE = 0.05
TEACHER_GAP_LIMIT_POINTS = 0.3
PENDING = "pending: computed after the study from saved checkpoints"

CORE_METRICS = (
    "in_dist_accuracy",
    "rotated_accuracy.mean",
    "rotated_accuracy.at_0",
    "rotated_accuracy.exact",
    "rotated_accuracy.other",
    "consistency.mean",
    "consistency.exact",
    "consistency.other",
    "invariance_kl.mean",
    "invariance_kl.exact",
    "invariance_kl.other",
)
CONSISTENCY_ON_CORRECT = (
    "consistency_on_correct.mean",
    "consistency_on_correct.exact",
    "consistency_on_correct.other",
)
SECONDARY_METRICS = ("consistency.mean", "consistency.exact", "consistency.other")

CONTRASTS = {
    "H1": {"A2": 1, "A0": -1},
    "H2": {"A2": 1, "A3": -1},
    "H3": {"A4": 1, "A1": -1},
    "H4": {"A4": 1, "A5": -1, "A2": -1, "A3": 1},
}
CONTRAST_LABELS = {
    "H1": "A2 − A0",
    "H2": "A2 − A3",
    "H3": "A4 − A1",
    "H4": "(A4 − A5) − (A2 − A3)",
}
PRIMARY_METRICS = {
    "H1": "in_dist_accuracy",
    "H2": "invariance_kl.mean",
    "H3": "invariance_kl.mean",
    "H4": "invariance_kl.mean",
}
GAP_CLOSED_PAIRS = (("A2", "teacher_g"), ("A3", "teacher_n"), ("A4", "teacher_g"), ("A5", "teacher_n"))
GAP_CLOSED_METRICS = (
    "in_dist_accuracy",
    "rotated_accuracy.mean",
    "invariance_kl.mean",
    "consistency.mean",
)


# Loading


def teacher_g_name(seed):
    return f"teacher_g_seed{seed}"


def teacher_n_name(width, seed):
    return f"teacher_n_w{width:g}_seed{seed}"


def read_json(path):
    if not path.exists():
        raise FileNotFoundError(f"missing result file: {path}")
    return json.loads(path.read_text())


def read_runs(raw_dir, names, expected_arm):
    records = [read_json(raw_dir / f"{name}.json") for name in names]
    for seed, (name, record) in enumerate(zip(names, records)):
        if record["arm"] != expected_arm or record["seed"] != seed:
            raise ValueError(f"{name}.json holds arm {record['arm']} seed {record['seed']}")
    return records


def load_study(raw_dir):
    raw_dir = Path(raw_dir)
    choice = read_json(raw_dir / "teacher_n_choice.json")
    width = choice["chosen_width"]
    models = {arm: read_runs(raw_dir, [f"{arm}_seed{s}" for s in SEEDS], arm) for arm in ARMS}
    models["teacher_g"] = read_runs(raw_dir, [teacher_g_name(s) for s in SEEDS], "teacher_g")
    models["teacher_n"] = read_runs(raw_dir, [teacher_n_name(width, s) for s in SEEDS], "teacher_n")
    screen = {
        candidate["width"]: read_json(raw_dir / f"{teacher_n_name(candidate['width'], SCREEN_SEED)}.json")
        for candidate in choice["candidates"]
    }
    return {
        "models": models,
        "width": width,
        "choice": choice,
        "screen": screen,
        "mechanism": read_json(raw_dir / "mechanism.json"),
    }


# Metrics


def metric(record, subset, name):
    value = record["evaluation"]["metrics"][subset]
    for key in name.split("."):
        value = value[key]
    return value


def has_metric(record, subset, name):
    try:
        metric(record, subset, name)
    except KeyError:
        return False
    return True


def available(records, subset, name):
    """True if every record has the metric, False if none has it; a partial set is an error."""
    present = [has_metric(record, subset, name) for record in records]
    if any(present) and not all(present):
        raise ValueError(f"{name} ({subset}) is present in only some records")
    return all(present)


def is_kl(name):
    return name.startswith("invariance_kl")


def per_angle(record, subset, measure):
    values = metric(record, subset, f"{measure}.per_angle")
    return {float(angle): value for angle, value in values.items()}


# Statistics


def t_interval(values):
    """Mean, SD (n − 1) and the 95% t-interval of the mean."""
    n = len(values)
    mean = statistics.fmean(values)
    sd = statistics.stdev(values)
    half_width = stats.t.ppf(0.5 + CONFIDENCE / 2, n - 1) * sd / math.sqrt(n)
    return mean, sd, mean - half_width, mean + half_width


def t_test_p(values):
    return float(stats.ttest_1samp(values, 0.0).pvalue)


def holm(p_values):
    """Holm-adjusted p-values, in the input order."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, i in enumerate(order):
        running_max = max(running_max, min(1.0, (m - rank) * p_values[i]))
        adjusted[i] = running_max
    return adjusted


def verdict(mean, p_holm):
    if p_holm < SIGNIFICANCE and mean > 0:
        return "supported"
    if p_holm < SIGNIFICANCE and mean < 0:
        return "contradicted"
    return "inconclusive"


def excludes_zero(low, high):
    return low > 0 or high < 0


# Tables


def summary_row(model, records, subset, name):
    row = {
        "model": model,
        "subset": subset,
        "metric": name,
        "parameters": records[0]["parameter_count"],
    }
    if not available(records, subset, name):
        return {**row, "mean": "", "sd": "", "n": 0, "note": PENDING}
    values = [metric(record, subset, name) for record in records]
    return {**row, "mean": statistics.fmean(values), "sd": statistics.stdev(values), "n": len(values), "note": ""}


def arm_summary(models):
    return [
        summary_row(model, records, subset, name)
        for model, records in models.items()
        for subset in SUBSETS
        for name in CORE_METRICS + CONSISTENCY_ON_CORRECT
    ]


def per_angle_summary(models, measure="rotated_accuracy"):
    rows = []
    for model, records in models.items():
        for subset in SUBSETS:
            by_seed = [per_angle(record, subset, measure) for record in records]
            for angle in sorted(by_seed[0]):
                values = [seed_values[angle] for seed_values in by_seed]
                rows.append(
                    {
                        "model": model,
                        "subset": subset,
                        "angle": angle,
                        "mean": statistics.fmean(values),
                        "sd": statistics.stdev(values),
                    }
                )
    return rows


def contrast_differences(models, weights, subset, name):
    """Per-seed contrast, negated for invariance KL so that positive = more invariant."""
    sign = -1 if is_kl(name) else 1
    return [
        sign * sum(weight * metric(models[arm][seed], subset, name) for arm, weight in weights.items())
        for seed in SEEDS
    ]


def contrast_row(models, hypothesis, subset, name):
    row = {
        "hypothesis": hypothesis,
        "contrast": CONTRAST_LABELS[hypothesis],
        "metric": name,
        "subset": subset,
        "positive_means": "more invariant" if name.startswith(("invariance_kl", "consistency")) else "more accurate",
    }
    records = [record for arm in CONTRASTS[hypothesis] for record in models[arm]]
    if not available(records, subset, name):
        return {**row, "note": PENDING}
    differences = contrast_differences(models, CONTRASTS[hypothesis], subset, name)
    mean, sd, low, high = t_interval(differences)
    return {
        **row,
        "mean": mean,
        "sd": sd,
        "ci_low": low,
        "ci_high": high,
        **{f"seed{seed}": difference for seed, difference in zip(SEEDS, differences)},
        "note": "",
    }


def primary_tests(models):
    rows = [contrast_row(models, h, "all_classes", PRIMARY_METRICS[h]) for h in CONTRASTS]
    p_values = [t_test_p([row[f"seed{seed}"] for seed in SEEDS]) for row in rows]
    for row, p, p_holm in zip(rows, p_values, holm(p_values)):
        row["p"] = p
        row["p_holm"] = p_holm
        row["verdict"] = verdict(row["mean"], p_holm)
    return rows


def secondary_contrasts(models):
    rows = []
    for hypothesis in CONTRASTS:
        for subset in SUBSETS:
            names = SECONDARY_METRICS + CONSISTENCY_ON_CORRECT
            if subset == "without_6_9":
                names = (PRIMARY_METRICS[hypothesis],) + names
            rows.extend(contrast_row(models, hypothesis, subset, name) for name in names)
    return rows


def teacher_row(name, record):
    calibration = record["calibration"]
    return {
        "name": name,
        "model": record["arm"],
        "width": record["config"]["width"],
        "seed": record["seed"],
        "parameters": record["parameter_count"],
        "best_epoch": record["training"]["best_epoch"],
        "best_val_accuracy": record["training"]["best_val_accuracy"],
        "calibration_val_accuracy": calibration["val_accuracy"],
        "tau": calibration["tau"],
        "val_ce_before": calibration["val_ce_before"],
        "val_ce_after": calibration["val_ce_after"],
    }


def teacher_table(study):
    width = study["width"]
    rows = [teacher_row(teacher_g_name(s), r) for s, r in zip(SEEDS, study["models"]["teacher_g"])]
    rows += [teacher_row(teacher_n_name(w, SCREEN_SEED), r) for w, r in study["screen"].items()]
    rows += [
        teacher_row(teacher_n_name(width, s), r)
        for s, r in zip(SEEDS, study["models"]["teacher_n"])
        if s != SCREEN_SEED
    ]
    return rows


def teacher_gap(models, width):
    g = statistics.fmean(r["training"]["best_val_accuracy"] for r in models["teacher_g"])
    n = statistics.fmean(r["training"]["best_val_accuracy"] for r in models["teacher_n"])
    gap_points = 100 * (g - n)
    within = abs(gap_points) <= TEACHER_GAP_LIMIT_POINTS
    return {
        "teacher_g_mean_val_accuracy": g,
        "teacher_n_width": width,
        "teacher_n_mean_val_accuracy": n,
        "gap_points": gap_points,
        "limit_points": TEACHER_GAP_LIMIT_POINTS,
        "status": "within limit" if within else "exceeds limit (limitation)",
    }


def mechanism_table(mechanism):
    rows = []
    for name, teacher in mechanism["teachers"].items():
        row = {k: teacher[k] for k in ("model", "width", "seed", "tau")}
        for support in ("on_support", "off_support"):
            for subset in SUBSETS:
                for measure, value in teacher[support][subset].items():
                    row[f"{support}.{subset}.{measure}"] = value
        rows.append({"name": name, **row})
    return rows


def mechanism_summary(mechanism, width):
    groups = {
        "teacher_g": [teacher_g_name(s) for s in SEEDS],
        f"teacher_n (w={width:g})": [teacher_n_name(width, s) for s in SEEDS],
    }
    rows = []
    for group, names in groups.items():
        teachers = [mechanism["teachers"][name] for name in names]
        for support in ("on_support", "off_support"):
            for subset in SUBSETS:
                for measure in ("invariance_kl", "consistency"):
                    values = [t[support][subset][measure] for t in teachers]
                    rows.append(
                        {
                            "teacher": group,
                            "support": support,
                            "subset": subset,
                            "measure": measure,
                            "mean": statistics.fmean(values),
                            "sd": statistics.stdev(values),
                        }
                    )
    return rows


def gap_closed_row(models, arm, teacher, name, subset="all_classes"):
    def values(model):
        return [metric(record, subset, name) for record in models[model]]

    a0, student, teacher_values = values("A0"), values(arm), values(teacher)
    mean, _, low, high = t_interval([t - a for t, a in zip(teacher_values, a0)])
    fraction = "not reported"
    if excludes_zero(low, high):
        fraction = (statistics.fmean(student) - statistics.fmean(a0)) / mean
    return {
        "arm": arm,
        "teacher": teacher,
        "metric": name,
        "subset": subset,
        "teacher_minus_a0_mean": mean,
        "teacher_minus_a0_ci_low": low,
        "teacher_minus_a0_ci_high": high,
        "fraction_closed": fraction,
    }


def gap_closed(models):
    return [
        gap_closed_row(models, arm, teacher, name)
        for arm, teacher in GAP_CLOSED_PAIRS
        for name in GAP_CLOSED_METRICS
    ]


def records_by_name(study):
    named = {f"{arm}_seed{s}": study["models"][arm][s] for arm in ARMS for s in SEEDS}
    named.update({teacher_g_name(s): r for s, r in zip(SEEDS, study["models"]["teacher_g"])})
    named.update({teacher_n_name(study["width"], s): r for s, r in zip(SEEDS, study["models"]["teacher_n"])})
    named.update({teacher_n_name(w, SCREEN_SEED): r for w, r in study["screen"].items()})
    return named


def provenance(study):
    named = records_by_name(study)
    return {
        "commits": sorted({record["git"]["commit"] for record in named.values()}),
        "dirty_runs": sorted(name for name, record in named.items() if record["git"]["dirty"]),
        "epochs": sorted({record["config"]["epochs"] for record in named.values()}),
    }


# Writing


def write_csv(path, rows):
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def fmt(name, value):
    if value is None or value == "":
        return "–"
    return f"{value:.4f}" if is_kl(name) else f"{100 * value:.2f}"


def fmt_interval(row):
    if row.get("note"):
        return row["note"]
    name = row["metric"]
    return f"{fmt(name, row['mean'])} [{fmt(name, row['ci_low'])}, {fmt(name, row['ci_high'])}]"


def markdown_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def primary_section(primary, secondary):
    header = ["H", "Contrast", "Metric", "Mean [95% CI]", "p", "p (Holm)", "Verdict"]
    rows = [
        [r["hypothesis"], r["contrast"], r["metric"], fmt_interval(r), f"{r['p']:.3g}", f"{r['p_holm']:.3g}", r["verdict"]]
        for r in primary
    ]
    without_6_9 = [
        [r["hypothesis"], r["contrast"], r["metric"], fmt_interval(r)]
        for r in secondary
        if r["subset"] == "without_6_9" and r["metric"] == PRIMARY_METRICS[r["hypothesis"]]
    ]
    return "\n\n".join(
        [
            "## 1. Primary tests (H1–H4)",
            "Mean of per-seed paired differences, n = 5 seeds, 95% t-interval (df = 4), "
            "two-sided t-test, Holm over the four tests. Power is low with n = 5. "
            "Accuracy in percentage points; invariance KL in nats, negated so that positive = "
            "more invariant. Verdicts per Deviations 2026-12-06.",
            markdown_table(header, rows),
            "Same contrasts with classes 6 and 9 removed (intervals only, not tested):",
            markdown_table(["H", "Contrast", "Metric", "Mean [95% CI]"], without_6_9),
        ]
    )


def secondary_section(secondary):
    rows = [
        [r["hypothesis"], r["contrast"], r["subset"], r["metric"], fmt_interval(r)]
        for r in secondary
        if r["metric"] != PRIMARY_METRICS[r["hypothesis"]]
    ]
    return "\n\n".join(
        [
            "## 2. Secondary contrasts (consistency; intervals only, no tests)",
            "Percentage points; positive = more invariant.",
            markdown_table(["H", "Contrast", "Subset", "Metric", "Mean [95% CI]"], rows),
        ]
    )


def summary_section(summary):
    names = CORE_METRICS + CONSISTENCY_ON_CORRECT[:1]
    parts = [
        "## 3. Per-model metrics (mean ± SD over 5 seeds, test set)",
        "Accuracy and consistency in %, invariance KL in nats. Teachers: raw logits (no τ).",
    ]
    for subset in SUBSETS:
        cells = {(r["model"], r["metric"]): r for r in summary if r["subset"] == subset}
        models = list(dict.fromkeys(r["model"] for r in summary))
        rows = []
        for model in models:
            row = [model, cells[(model, names[0])]["parameters"]]
            for name in names:
                cell = cells[(model, name)]
                row.append("pending" if cell["note"] else f"{fmt(name, cell['mean'])} ± {fmt(name, cell['sd'])}")
            rows.append(row)
        parts += [f"### {subset}", markdown_table(["Model", "Parameters", *names], rows)]
    if any(r["note"] for r in summary):
        parts.append(f"consistency_on_correct: {PENDING}.")
    return "\n\n".join(parts)


def teacher_section(teachers, gap, choice):
    rows = [
        [
            t["name"], t["parameters"], t["best_epoch"], f"{100 * t['best_val_accuracy']:.2f}",
            f"{100 * t['calibration_val_accuracy']:.2f}", f"{t['tau']:.4f}",
            f"{t['val_ce_before']:.4f}", f"{t['val_ce_after']:.4f}",
        ]
        for t in teachers
    ]
    screen = [
        [f"{c['width']:g}", f"{100 * c['best_val_accuracy']:.2f}", f"{100 * c['abs_difference']:.2f}",
         "chosen" if c["width"] == choice["chosen_width"] else ""]
        for c in choice["candidates"]
    ]
    gap_line = (
        f"5-seed mean best val accuracy: G {100 * gap['teacher_g_mean_val_accuracy']:.2f}%, "
        f"N (w={gap['teacher_n_width']:g}) {100 * gap['teacher_n_mean_val_accuracy']:.2f}%; "
        f"gap G − N = {gap['gap_points']:.2f} points vs. limit {gap['limit_points']} → **{gap['status']}**."
    )
    return "\n\n".join(
        [
            "## 4. Teachers (validation set)",
            markdown_table(
                ["Teacher", "Parameters", "Best epoch", "Best val acc %", "Calib. val acc %", "τ", "Val CE before", "Val CE after"],
                rows,
            ),
            gap_line,
            f"Width screen (seed {choice['seed']}; teacher G {100 * choice['teacher_g_best_val_accuracy']:.2f}%):",
            markdown_table(["w", "Best val acc %", "|Δ| points", ""], screen),
        ]
    )


def mechanism_section(summary):
    rows = [
        [r["teacher"], r["support"], r["subset"], r["measure"],
         f"{fmt(r['measure'], r['mean'])} ± {fmt(r['measure'], r['sd'])}"]
        for r in summary
    ]
    return "\n\n".join(
        [
            "## 5. Teacher mechanism check (§5.1, validation set, calibrated teachers)",
            "Mean ± SD over 5 seeds. Consistency in %, KL in nats. Per-teacher values in mechanism.csv.",
            markdown_table(["Teacher", "Support", "Subset", "Measure", "Mean ± SD"], rows),
        ]
    )


def gap_closed_section(rows):
    def fraction(r):
        value = r["fraction_closed"]
        return value if isinstance(value, str) else f"{value:.2f}"

    table = [
        [r["arm"], r["teacher"], r["metric"],
         f"{fmt(r['metric'], r['teacher_minus_a0_mean'])} [{fmt(r['metric'], r['teacher_minus_a0_ci_low'])}, "
         f"{fmt(r['metric'], r['teacher_minus_a0_ci_high'])}]",
         fraction(r)]
        for r in rows
    ]
    return "\n\n".join(
        [
            "## 6. Fraction of the teacher − A0 gap closed (all classes, raw logits)",
            "(m_S − m_A0)/(m_T − m_A0), reported only if the 95% t-interval of the per-seed "
            "teacher − A0 difference excludes 0 (Deviations 2026-12-06).",
            markdown_table(["Arm", "Teacher", "Metric", "Teacher − A0 [95% CI]", "Fraction closed"], table),
        ]
    )


def provenance_section(info):
    dirty = ", ".join(info["dirty_runs"]) or "none"
    return (
        f"Commits: {', '.join(info['commits'])}. Runs with a dirty tree: {dirty}. "
        f"Epochs: {', '.join(map(str, info['epochs']))}."
    )


# Figures


def plot_learning_curves(models, path):
    figure, axes = plt.subplots(2, 4, figsize=(16, 7), sharey=True)
    for axis, (model, records) in zip(axes.flat, models.items()):
        curves = [record["training"]["val_accuracy"] for record in records]
        epochs = range(1, len(curves[0]) + 1)
        for curve in curves:
            axis.plot(epochs, [100 * v for v in curve], color="tab:blue", alpha=0.35, linewidth=1)
        mean_curve = [100 * statistics.fmean(values) for values in zip(*curves)]
        axis.plot(epochs, mean_curve, color="tab:blue", linewidth=2.5)
        axis.set_title(model)
        axis.set_xlabel("epoch")
        axis.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        axis.grid(alpha=0.3)
    for axis in axes[:, 0]:
        axis.set_ylabel("validation accuracy (%)")
    figure.suptitle("Learning curves: thin = seed, bold = mean")
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def plot_per_angle(axis, models, measure, ylabel):
    for index, (model, records) in enumerate(models.items()):
        by_seed = [per_angle(record, "all_classes", measure) for record in records]
        angles = sorted(by_seed[0])
        means = [100 * statistics.fmean(s[a] for s in by_seed) for a in angles]
        sds = [100 * statistics.stdev(s[a] for s in by_seed) for a in angles]
        color = plt.get_cmap("tab10")(index)
        style = "--" if model.startswith("teacher") else "-"
        axis.plot(angles, means, style, color=color, label=model, linewidth=1.8)
        axis.fill_between(
            angles, [m - s for m, s in zip(means, sds)], [m + s for m, s in zip(means, sds)],
            color=color, alpha=0.15,
        )
    axis.set_xlabel("rotation angle (degrees)")
    axis.set_ylabel(ylabel)
    axis.set_xticks(range(0, 360, 45))
    axis.grid(alpha=0.3)


def plot_rotated_vs_angle(models, path):
    figure, (left, right) = plt.subplots(1, 2, figsize=(15, 5.5))
    plot_per_angle(left, models, "rotated_accuracy", "rotated accuracy (%)")
    plot_per_angle(right, models, "consistency", "consistency with 0° prediction (%)")
    left.set_title("Rotated accuracy (24 angles)")
    right.set_title("Consistency (23 non-zero angles)")
    right.legend(loc="lower right", fontsize=9)
    figure.suptitle("All classes; mean over 5 seeds with ±SD band; teachers dashed (raw logits)")
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


# Main


def main(raw_dir, out_dir):
    out_dir = Path(out_dir)
    figures_dir = out_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    study = load_study(raw_dir)
    models = study["models"]
    summary = arm_summary(models)
    primary = primary_tests(models)
    secondary = secondary_contrasts(models)
    teachers = teacher_table(study)
    gap = teacher_gap(models, study["width"])
    mechanism_rows = mechanism_summary(study["mechanism"], study["width"])
    closed = gap_closed(models)

    write_csv(out_dir / "arm_summary.csv", summary)
    write_csv(out_dir / "rotated_accuracy_per_angle.csv", per_angle_summary(models))
    write_csv(out_dir / "primary_tests.csv", primary)
    write_csv(out_dir / "secondary_contrasts.csv", secondary)
    write_csv(out_dir / "teachers.csv", teachers)
    write_csv(out_dir / "teacher_gap.csv", [gap])
    write_csv(out_dir / "mechanism.csv", mechanism_table(study["mechanism"]))
    write_csv(out_dir / "mechanism_summary.csv", mechanism_rows)
    write_csv(out_dir / "gap_closed.csv", closed)

    sections = [
        "# Pilot study: tables",
        provenance_section(provenance(study)),
        primary_section(primary, secondary),
        secondary_section(secondary),
        summary_section(summary),
        teacher_section(teachers, gap, study["choice"]),
        mechanism_section(mechanism_rows),
        gap_closed_section(closed),
        "## Figures\n\n![Learning curves](figures/learning_curves.png)\n\n"
        "![Rotated accuracy and consistency vs angle](figures/rotated_vs_angle.png)",
    ]
    (out_dir / "tables.md").write_text("\n\n".join(sections) + "\n")

    plot_learning_curves(models, figures_dir / "learning_curves.png")
    plot_rotated_vs_angle(models, figures_dir / "rotated_vs_angle.png")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", type=Path, default=REPO_ROOT / "results" / "raw")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "tables")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args.raw, args.out)
