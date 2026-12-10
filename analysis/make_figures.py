import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

from analyze_results import LANGUAGE_LABELS, MODEL_LABELS, REPAIR_CONDITIONS, ROOT


PALETTE = ("#0072B2", "#E69F00", "#009E73", "#CC79A7")
MODEL_COLORS = dict(zip(MODEL_LABELS, PALETTE, strict=True))
CONDITION_LABELS = {
    "prefix": "Prefix", "placebo_repair": "Placebo", "gold_repair": "Repaired",
    "relevant_only": "Relevant only", "retrieval": "Retrieval",
}


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tables", type=Path, default=ROOT / "results" / "paper_analysis")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "paper_analysis" / "figures")
    parser.add_argument("--font-dir", type=Path)
    return parser.parse_args()


def set_style(font_directory):
    font_name = "Times New Roman"
    if font_directory is not None:
        for path in sorted(font_directory.iterdir()):
            if path.suffix.lower() in (".ttf", ".ttc", ".otf"):
                font_manager.fontManager.addfont(str(path))
    try:
        font_manager.findfont(font_manager.FontProperties(family=font_name), fallback_to_default=False)
    except ValueError as error:
        raise RuntimeError("Install Times New Roman or pass --font-dir with its font files.") from error
    plt.rcParams.update({
        "font.family": font_name,
        "font.size": 18,
        "axes.labelsize": 20,
        "xtick.labelsize": 18,
        "ytick.labelsize": 18,
        "legend.fontsize": 18,
        "figure.dpi": 120,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def read_table(folder, name):
    path = folder / name
    if not path.is_file():
        raise FileNotFoundError(f"Run python analysis/analyze_results.py first. Missing {path}")
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def save_figure(figure, directory, name):
    for extension in ("pdf", "png"):
        figure.savefig(directory / f"{name}.{extension}", bbox_inches="tight", dpi=300)
    plt.close(figure)


def center(row):
    return 100 * float(row["mean"])


def error(row):
    value = center(row)
    return value - 100 * float(row["lo"]), 100 * float(row["hi"]) - value


def draw_interval(axis, row, y, color, label=None):
    bounds = np.array(error(row)).reshape(2, 1)
    axis.errorbar(center(row), y, xerr=bounds, marker="o", color=color,
                  markersize=7, capsize=4, linewidth=1.7, label=label)


def repair_accuracy(index, out):
    fig, ax = plt.subplots(figsize=(11, 5.6), layout="constrained")
    x = np.arange(len(MODEL_LABELS))
    width = .19
    for i, condition in enumerate(REPAIR_CONDITIONS):
        bars = ax.bar(x + (i - 1.5) * width,
                      [center(index[model, "all", condition]) for model in MODEL_LABELS],
                      width, label=CONDITION_LABELS[condition], color=PALETTE[i])
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=14)
    ax.set_xticks(x, MODEL_LABELS.values())
    ax.set_ylim(0, 98)
    ax.set_ylabel("Accuracy (%)")
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    ax.legend(ncols=4, loc="upper center", frameon=False)
    save_figure(fig, out, "01_matched_repair_accuracy")


def repair_effects(index, out):
    fig, ax = plt.subplots(figsize=(8.4, 4.6), layout="constrained")
    for y, key in enumerate(MODEL_LABELS):
        draw_interval(ax, index[key, "all", "repair_gain"], y, MODEL_COLORS[key])
    ax.set_yticks(range(len(MODEL_LABELS)), MODEL_LABELS.values())
    ax.invert_yaxis()
    ax.axvline(0, color=".45", linestyle="--", linewidth=1)
    ax.grid(axis="x", alpha=.2)
    ax.set_xlim(-3, 54)
    ax.set_xlabel("Repair minus placebo (percentage points)")
    save_figure(fig, out, "02_matched_repair_effects")


def heatmap(matrix, rows, columns, label, out, name, limits=None):
    fig, ax = plt.subplots(figsize=(9, 6.6), layout="constrained")
    limits = limits or (min(0, float(matrix.min())), float(matrix.max()))
    view = ax.imshow(matrix, cmap="RdBu_r" if limits[0] < 0 else "Blues",
                     vmin=limits[0], vmax=limits[1], aspect="auto")
    ax.set_xticks(range(len(columns)), columns)
    ax.set_yticks(range(len(rows)), rows)
    for y, row in enumerate(matrix):
        for x, value in enumerate(row):
            color = "white" if view.norm(value) > .72 or (limits[0] < 0 and view.norm(value) < .2) else "#17222A"
            ax.text(x, y, f"{value:.1f}", color=color, ha="center", va="center", fontsize=18)
    bar = fig.colorbar(view, ax=ax, pad=.025)
    bar.set_label(label)
    save_figure(fig, out, name)


def language_repair(index, out):
    matrix = np.array([[center(index[model, language, "repair_gain"]) for model in MODEL_LABELS]
                       for language in LANGUAGE_LABELS])
    heatmap(matrix, list(LANGUAGE_LABELS.values()), list(MODEL_LABELS.values()),
            "Repair gain (pp)", out, "03_repair_by_language")


def budget_figures(rows, out):
    index = {(r["scope"], r["condition"], r["budget"], r["metric"]): r for r in rows}
    budgets = sorted({int(r["budget"]) for r in rows if r["condition"] == "prefix"})
    labels = [f"{b:,}" for b in budgets]
    x = np.arange(len(budgets))
    fig, ax = plt.subplots(figsize=(8.6, 5.6), layout="constrained")
    bottom = np.zeros(len(budgets))
    for key, name, color in zip(("complete", "partial", "excluded"), ("Complete", "Partial", "Excluded"),
                                (PALETTE[0], PALETTE[1], "#A6A6A6"), strict=True):
        values = np.array([center(index["all", "prefix", str(b), key]) for b in budgets])
        bars = ax.bar(x, values, bottom=bottom, width=.61, color=color, label=name)
        ax.bar_label(bars, labels=[f"{v:.1f}" if v >= 7 else "" for v in values],
                     label_type="center", color="white" if key == "complete" else "#17222A", fontsize=16)
        bottom += values
    ax.set_ylim(0, 113)
    ax.set_xticks(x, labels)
    ax.set_xlabel("Input-token budget")
    ax.set_ylabel("Share of prompts (%)")
    ax.legend(ncols=3, loc="upper center", frameon=False)
    save_figure(fig, out, "04_passage_retention_by_budget")

    fig, ax = plt.subplots(figsize=(8.6, 5.4), layout="constrained")
    values = [index["all", "prefix", str(b), "accuracy"] for b in budgets]
    ax.errorbar(x, [center(r) for r in values], yerr=np.array([error(r) for r in values]).T,
                color=PALETTE[0], marker="o", capsize=4, label="Prefix")
    for condition, label, color in (("relevant_only", "Relevant only", PALETTE[2]),
                                     ("question_only", "Question only", PALETTE[1])):
        ax.axhline(center(index["all", condition, "", "accuracy"]), color=color, ls="--", label=label)
    ax.set_xticks(x, labels)
    ax.set_ylim(15, 68)
    ax.set_xlabel("Input-token budget")
    ax.set_ylabel("Accuracy (%)")
    ax.grid(axis="y", alpha=.2)
    ax.legend(loc="lower right", frameon=False)
    save_figure(fig, out, "05_accuracy_by_budget")

    matrix = np.array([[center(index[lang, "prefix", str(b), "complete"]) for b in budgets]
                       for lang in LANGUAGE_LABELS])
    heatmap(matrix, list(LANGUAGE_LABELS.values()), labels, "Complete evidence (%)",
            out, "06_retention_by_language", (0, 100))


def position_figures(rows, out):
    index = {r["contrast"]: r for r in rows if r["language"] == "all"}
    slots = ("early", "middle", "late")
    fig, ax = plt.subplots(figsize=(8.4, 4.9), layout="constrained")
    for y, slot in enumerate(slots):
        draw_interval(ax, index["repair_" + slot], y, PALETTE[0])
    draw_interval(ax, index["repair_edges_minus_middle"], 3, PALETTE[1])
    ax.set_yticks(range(4), ("Early", "Middle", "Late", "Edges minus middle"))
    ax.invert_yaxis()
    ax.axvline(0, color=".45", linestyle="--", linewidth=1)
    ax.set_xlabel("Repair contrast (percentage points)")
    ax.grid(axis="x", alpha=.2)
    save_figure(fig, out, "07_evidence_position")

    fig, ax = plt.subplots(figsize=(8.4, 5), layout="constrained")
    x = np.arange(len(slots))
    for key, label, color in (("gold", "Repaired", PALETTE[0]), ("placebo", "Placebo", PALETTE[1])):
        values = [index[f"{key}_{slot}"] for slot in slots]
        ax.errorbar(x, [center(r) for r in values], yerr=np.array([error(r) for r in values]).T,
                    color=color, marker="o", capsize=4, label=label)
    ax.set_xticks(x, [p.title() for p in slots])
    ax.set_ylim(0, 70)
    ax.set_ylabel("Accuracy (%)")
    ax.set_xlabel("Passage position")
    ax.grid(axis="y", alpha=.2)
    ax.legend(loc="upper right", frameon=False)
    save_figure(fig, out, "08_position_condition_accuracy")


def natural_figures(rows, out):
    sets = [("mlqa", "eng_Latn", "MLQA English"), ("mlqa", "hin_Deva", "MLQA Hindi"),
            ("tydi", "ben_Beng", "TyDi QA Bangla")]
    index = {(r["dataset"], r["language"], r["prefix_answer_span"], r["metric"]): r for r in rows
             if r["contrast"] == "oracle_minus_prefix"}
    for metric, name, label in (("f1", "09_natural_qa_f1", "F1"), ("exact_match", "10_natural_qa_em", "EM")):
        fig, ax = plt.subplots(figsize=(9.4, 5), layout="constrained")
        for y, (dataset, lang, _) in enumerate(sets):
            for j, (state, color) in enumerate((("excluded", PALETTE[0]), ("retained", PALETTE[1]))):
                draw_interval(ax, index[dataset, lang, state, metric], y + (-.15 if j == 0 else .15),
                              color, f"Span {state}" if y == 0 else None)
        ax.set_yticks(range(3), [label for _, _, label in sets])
        ax.set_ylim(2.65, -.75)
        ax.axvline(0, color=".45", ls="--", lw=1)
        ax.grid(axis="x", alpha=.2)
        ax.set_xlabel(f"Answer-centered window minus prefix ({label} points)")
        ax.legend(loc="upper right", ncols=2, frameon=False)
        save_figure(fig, out, name)


def robustness(index, out):
    fig, ax = plt.subplots(figsize=(11, 5.8), layout="constrained")
    scopes = (("all", "All pairs"), ("non_english", "Without English"),
              ("within_16_tokens", "Within 16 tokens"), ("valid_answers", "Valid answers"))
    for y, key in enumerate(MODEL_LABELS):
        for i, (scope, label) in enumerate(scopes):
            draw_interval(ax, index[key, scope, "repair_gain"], y + (i - 1.5) * .14,
                          PALETTE[i], label if y == 0 else None)
    ax.set_yticks(range(4), MODEL_LABELS.values())
    ax.set_ylim(3.6, -.8)
    ax.axvline(0, color=".45", ls="--", lw=1)
    ax.set_xlabel("Repair minus placebo (percentage points)")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.01), ncols=2, frameon=False)
    ax.grid(axis="x", alpha=.2)
    save_figure(fig, out, "11_repair_sensitivity")


def retrieval(rows, out):
    index = {row["condition"]: row for row in rows if row["scope"] == "all"}
    conditions = ("prefix", "placebo_repair", "retrieval", "gold_repair", "relevant_only")
    fig, ax = plt.subplots(figsize=(8.6, 5.3), layout="constrained")
    for y, key in enumerate(conditions):
        draw_interval(ax, index[key], y, PALETTE[2] if key == "retrieval" else PALETTE[0])
    ax.set_yticks(range(len(conditions)), [CONDITION_LABELS[k] for k in conditions])
    ax.invert_yaxis()
    ax.set_xlabel("Qwen 3B accuracy (%)")
    ax.grid(axis="x", alpha=.2)
    save_figure(fig, out, "12_retrieval_comparison")


def main():
    args = parse_arguments()
    set_style(args.font_dir)
    args.output.mkdir(parents=True, exist_ok=True)
    repair = read_table(args.tables, "repair_results.csv")
    index = {(r["model"], r["scope"], r["metric"]): r for r in repair}
    repair_accuracy(index, args.output)
    repair_effects(index, args.output)
    language_repair(index, args.output)
    budget_figures(read_table(args.tables, "budget_results.csv"), args.output)
    position_figures(read_table(args.tables, "position_contrasts.csv"), args.output)
    natural_figures(read_table(args.tables, "natural_contrasts.csv"), args.output)
    robustness(index, args.output)
    retrieval(read_table(args.tables, "retrieval_results.csv"), args.output)
    print(f"Saved 12 figures as PDF and PNG to {args.output}")


if __name__ == "__main__":
    main()
