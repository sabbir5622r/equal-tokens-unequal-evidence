import argparse
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evidence_budget.analysis import interval, load_outcomes, primary_measure, write_csv
from evidence_budget.common import file_hash, read_json, write_json
from evidence_budget.replication import analyze_replications
from experiments.natural_replication import analyze as analyze_natural
from experiments.position_experiment import analyze as analyze_position


ARCHIVES = {
    "flagship-qwen-sweep-results.zip": "flagship-qwen",
    "flagship-gemma-repair-rerun.zip": "flagship-gemma-repair-bf16",
    "qwen7b-repair-checkpoint.zip": "qwen7b-repair",
    "gemma12b-repair-checkpoint.zip": "gemma12b-repair",
    "qwen7b-position-checkpoint.zip": "qwen7b-position-control",
    "qwen7b-natural-qa-checkpoint.zip": "qwen7b-natural-qa",
}
REPAIR_CONDITIONS = ("prefix", "placebo_repair", "gold_repair", "relevant_only")
LANGUAGES = ("eng_Latn", "ben_Beng", "hin_Deva", "urd_Arab", "npi_Deva", "sin_Sinh", "pbt_Arab")
MODEL_LABELS = {"qwen": "Qwen 3B", "gemma": "Gemma 4B", "qwen7b": "Qwen 7B", "gemma12b": "Gemma 12B"}
LANGUAGE_LABELS = dict(zip(LANGUAGES, ("English", "Bangla", "Hindi", "Urdu", "Nepali", "Sinhala", "Southern Pashto"), strict=True))


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "paper_analysis")
    return parser.parse_args()


def restore_runs(results, destination):
    for name, root in ARCHIVES.items():
        archive = results / name
        if not archive.is_file():
            raise FileNotFoundError(f"Missing experiment archive: {archive}")
        with ZipFile(archive) as bundle:
            seen = set()
            roots = {PurePosixPath(entry.filename).parts[0] for entry in bundle.infolist()
                     if not entry.is_dir() and PurePosixPath(entry.filename).parts}
            if len(roots) != 1:
                raise ValueError(f"Expected one checkpoint root in {archive}")
            source_root = next(iter(roots))
            for entry in bundle.infolist():
                if entry.is_dir():
                    continue
                relative = PurePosixPath(entry.filename)
                if (len(relative.parts) < 2 or relative.parts[:1] != (source_root,) or relative.is_absolute()
                        or ".." in relative.parts or "\\" in entry.filename):
                    raise ValueError(f"Unexpected archive member: {entry.filename}")
                if relative.name not in {"plan.jsonl", "plan_manifest.json", "flagship_manifest.json",
                                         "repair_coverage.json", "position_coverage.json", "natural_coverage.json",
                                         "replication_coverage.json", "position_experiment.py", "natural_replication.py",
                                         "benchmark.json", "multilingual_probe.json", "probe.json",
                                         "natural_smoke.json", "position_smoke.json"} and not relative.name.startswith(
                                             ("execution-", "predictions-")):
                    continue
                if relative in seen:
                    raise ValueError(f"Duplicate archive member: {entry.filename}")
                seen.add(relative)
                local = destination.joinpath(root, *relative.parts[1:])
                local.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(entry) as source, local.open("wb") as output:
                    shutil.copyfileobj(source, output)
    return {name: file_hash(results / name) for name in ARCHIVES}


def load_run(run, expected):
    manifest, rows, _ = load_outcomes(run, False)
    execution = read_json(run / "execution-001-000.json")
    if (execution["complete"] != expected or execution["expected"] != expected or len(rows) != expected
            or execution["stop_reason"] != "finished" or execution["failures_this_call"]
            or execution["fingerprint"]["plan_sha256"] != manifest["plan_sha256"]):
        raise ValueError(f"Unexpected completion record: {run}")
    if any(row["budget"] is not None and row["input_tokens"] > row["budget"] for row in rows):
        raise ValueError(f"Budget exceeded: {run}")
    return manifest, rows, execution


def group_conditions(rows):
    groups = defaultdict(dict)
    for row in rows:
        key = row["example_id"], row["language"]
        condition = row["condition"]
        if condition in groups[key]:
            raise ValueError(f"Repeated condition: {key}/{condition}")
        groups[key][condition] = row
    return groups


def estimate(items, config):
    return interval(items, config["bootstrap_draws"], config["seed"])


def repair_results(runs, config, out):
    groups = {model: group_conditions(rows) for model, rows in runs.items()}
    shared = sorted(set.intersection(*(set(items) for items in groups.values())))
    if len(shared) != 431:
        raise ValueError(f"Expected 431 shared repair pairs, found {len(shared)}")
    scopes = {
        "all": shared,
        "non_english": [key for key in shared if key[1] != "eng_Latn"],
        "within_16_tokens": [
            key for key in shared if all(abs(items[key]["gold_repair"]["input_tokens"]
                                          - items[key]["placebo_repair"]["input_tokens"]) <= 16
                                        for items in groups.values())
        ],
        "valid_answers": [
            key for key in shared if all(not items[key][c]["format_failure"] for items in groups.values()
                                        for c in ("gold_repair", "placebo_repair"))
        ],
    }
    scopes.update({lang: [key for key in shared if key[1] == lang] for lang in LANGUAGES})
    table, quality, retrieval = [], [], []
    for model, items in groups.items():
        for scope, keys in scopes.items():
            values = defaultdict(list)
            for key in keys:
                group = items[key]
                cluster = group["prefix"]["cluster"]
                scores = {c: primary_measure(group[c]) for c in REPAIR_CONDITIONS}
                statistics = {**scores, "repair_gain": scores["gold_repair"] - scores["placebo_repair"],
                              "repair_minus_prefix": scores["gold_repair"] - scores["prefix"],
                              "remaining_gap": scores["relevant_only"] - scores["gold_repair"]}
                for metric, value in statistics.items():
                    values[metric].append((cluster, value))
            table.extend({"model": model, "scope": scope, "metric": name, **estimate(values[name], config)}
                         for name in values)
        counts = Counter((r["language"], r["condition"]) for r in runs[model])
        invalid = Counter((r["language"], r["condition"]) for r in runs[model] if r["format_failure"])
        quality.extend({"model": model, "language": lang, "condition": name,
                        "predictions": n, "invalid": invalid[lang, name]}
                       for (lang, name), n in sorted(counts.items()))
    for scope in ("all", *LANGUAGES):
        subset = [groups["qwen"][key] for key in scopes[scope]]
        for condition in ("prefix", "placebo_repair", "retrieval", "gold_repair", "relevant_only"):
            retrieval.append({"scope": scope, "condition": condition,
                              **estimate([(g[condition]["cluster"], primary_measure(g[condition])) for g in subset], config)})
        retrieval.append({"scope": scope, "condition": "retrieval_minus_prefix",
                          **estimate([(g["prefix"]["cluster"], primary_measure(g["retrieval"]) -
                                      primary_measure(g["prefix"])) for g in subset], config)})
    write_csv(out / "repair_results.csv", table)
    write_csv(out / "repair_response_quality.csv", quality)
    write_csv(out / "retrieval_results.csv", retrieval)
    return table


def sweep_results(rows, config, out):
    prefix = [row for row in rows if row["condition"] == "prefix"]
    counts = Counter((r["example_id"], r["language"]) for r in prefix)
    shared = {key for key, n in counts.items() if n == len(config["budgets"]["belebele"])}
    if len(shared) != 834:
        raise ValueError(f"Expected 834 complete budget panels, found {len(shared)}")
    groups = defaultdict(list)
    for row in rows:
        if (row["example_id"], row["language"]) not in shared:
            continue
        for scope in ("all", row["language"]):
            groups[scope, row["condition"], row["budget"]].append(row)
    summary = []
    for (scope, condition, budget), group in groups.items():
        metrics = {"accuracy": primary_measure, "complete": lambda r: r["passage_state"] == "complete",
                   "partial": lambda r: r["passage_state"] == "partial",
                   "excluded": lambda r: r["passage_state"] == "absent",
                   "retained_passages": lambda r: len(r["complete_passage_ids"])}
        for name, measure in metrics.items():
            summary.append({"scope": scope, "condition": condition, "budget": budget, "metric": name,
                            **estimate([(r["cluster"], measure(r)) for r in group], config)})
        for state in ("complete", "partial", "absent"):
            values = [(r["cluster"], primary_measure(r)) for r in group if r["passage_state"] == state]
            if values:
                summary.append({"scope": scope, "condition": condition, "budget": budget,
                                "metric": f"accuracy_{state}", **estimate(values, config)})
    write_csv(out / "budget_results.csv", summary)


def compute_results(runs, out):
    table = []
    for name, manifest, rows, execution, run in runs:
        fingerprint = execution["fingerprint"]
        probe_file = next((run / f for f in ("probe.json", "multilingual_probe.json", "position_smoke.json",
                                             "natural_smoke.json") if (run / f).exists()), None)
        probe = read_json(probe_file) if probe_file else {}
        peaks = [r["reserved_peak_bytes"] for r in probe.get("trials", []) if "reserved_peak_bytes" in r]
        seconds = execution["wall_seconds_this_call"]
        table.append({"run": name, "model": manifest["model"]["id"], "gpu": fingerprint["device"],
                      "precision": manifest["model"]["precision"], "quantization": manifest["model"].get("quantization", ""),
                      "predictions": len(rows), "attempted_this_call": execution["attempted_this_call"],
                      "wall_minutes_this_call": seconds / 60,
                      "probe_peak_reserved_gib": max(peaks) / 2**30 if peaks else None,
                      "mean_input_tokens": sum(r["input_tokens"] for r in rows) / len(rows),
                      "mean_output_tokens": sum(r["output_tokens"] for r in rows) / len(rows),
                      "answered_per_second": execution["attempted_this_call"] / seconds,
                      "format_failures": sum(r["format_failure"] for r in rows)})
    write_csv(out / "compute.csv", table)
    return table


def read_table(path):
    import csv

    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def points(value, signed=False):
    return f"{100 * float(value):{'+.1f' if signed else '.1f'}}"


def effect(row):
    return f"{points(row['mean'], True)} [{points(row['lo'])}, {points(row['hi'])}]"


def latex_table(path, label, caption, headers, rows, notes):
    end = " " + chr(92) * 2
    text = [
        r"\begin{table*}[t]", r"\centering", r"\small",
        r"\caption{" + caption + "}", r"\label{" + label + "}",
        r"\begin{tabular}{l" + "r" * (len(headers) - 1) + "}",
        r"\toprule", " & ".join(headers) + end, r"\midrule",
        *(" & ".join(str(cell) for cell in row) + end for row in rows),
        r"\bottomrule", r"\end{tabular}", r"\par\smallskip",
        r"\begin{minipage}{0.94\textwidth}", r"\footnotesize " + notes,
        r"\end{minipage}", r"\end{table*}", "",
    ]
    path.write_text("\n".join(text), encoding="utf-8")


def paper_tables(out, repair, compute):
    tables = out / "latex"
    tables.mkdir(exist_ok=True)
    lookup = {(r["model"], r["scope"], r["metric"]): r for r in repair}

    def get(model, scope, metric):
        return lookup[model, scope, metric]

    latex_table(tables / "01_matched_repair.tex", "tab:matched-repair", "Matched evidence repair on Belebele.",
                ("Model", "Prefix", "Placebo", "Repaired", "Relevant only", r"Gain [95\% CI]"),
                [(label, *(points(get(key, "all", c)["mean"]) for c in REPAIR_CONDITIONS),
                  effect(get(key, "all", "repair_gain"))) for key, label in MODEL_LABELS.items()],
                "Accuracy is in percent. Gain is repaired minus placebo, in percentage points, on 431 shared question--language pairs.")
    latex_table(tables / "02_language_repair.tex", "tab:language-repair", "Repair gains by language.",
                ("Language", "Pairs", *MODEL_LABELS.values()),
                [(label, get("qwen", lang, "repair_gain")["n"],
                  *(effect(get(key, lang, "repair_gain")) for key in MODEL_LABELS))
                 for lang, label in LANGUAGE_LABELS.items()],
                r"Entries are percentage-point gains with 95\% source-cluster bootstrap intervals.")
    pos = {r["contrast"]: r for r in read_table(out / "position_contrasts.csv") if r["language"] == "all"}
    latex_table(tables / "03_evidence_position.tex", "tab:evidence-position", "Repair by passage position on held-out Belebele sources.",
                ("Position", "Placebo", "Repaired", r"Gain [95\% CI]"),
                [(p.title(), points(pos["placebo_" + p]["mean"]), points(pos["gold_" + p]["mean"]),
                  effect(pos["repair_" + p])) for p in ("early", "middle", "late")],
                "Qwen 7B, 224 question--language pairs. Mean edge gain minus middle gain: "
                + effect(pos["repair_edges_minus_middle"]) + " percentage points.")
    natural = read_table(out / "natural_contrasts.csv")
    pairs = {(r["dataset"], r["language"], r["prefix_answer_span"], r["metric"]): r for r in natural
             if r["contrast"] == "oracle_minus_prefix"}
    latex_table(tables / "04_natural_qa.tex", "tab:natural-qa", "Same-budget answer-centered window gains in natural-context QA.",
                ("Dataset and language", "Prefix span", "Questions", r"EM [95\% CI]", r"F1 [95\% CI]"),
                [(f"{label} {LANGUAGE_LABELS[lang]}", state.title(), pairs[ds, lang, state, "f1"]["n"],
                  effect(pairs[ds, lang, state, "exact_match"]), effect(pairs[ds, lang, state, "f1"]))
                 for ds, label, lang in (("mlqa", "MLQA", "eng_Latn"), ("mlqa", "MLQA", "hin_Deva"),
                                         ("tydi", "TyDi QA", "ben_Beng")) for state in ("excluded", "retained")],
                "Qwen 7B. Windows use 256 input tokens on MLQA and 192 on TyDi QA. The answer-centered window uses gold annotations.")
    latex_table(tables / "05_robustness.tex", "tab:repair-robustness", "Sensitivity of the matched repair gain.",
                ("Model", "All pairs", "Without English", r"$\leq$16-token gap", "Valid answers"),
                [(label, *(effect(get(model, scope, "repair_gain")) for scope in
                           ("all", "non_english", "within_16_tokens", "valid_answers")))
                 for model, label in MODEL_LABELS.items()],
                r"Each column uses the shared subset for all four models. Entries are percentage-point gains with 95\% intervals.")
    latex_table(tables / "06_compute.tex", "tab:compute", "Inference execution records.",
                ("Run", "Predictions", "Wall minutes", "Probe peak GiB", "Format failures"),
                [(r["run"].replace("_", r"\_"), r["predictions"], f"{r['wall_minutes_this_call']:.1f}",
                  "--" if r["probe_peak_reserved_gib"] is None else f"{r['probe_peak_reserved_gib']:.2f}",
                  r["format_failures"]) for r in compute],
                "Wall times are for the recorded evaluation invocation. Peak reserved CUDA memory comes from the separate smoke probe.")

    budgets = defaultdict(dict)
    for row in read_table(out / "budget_results.csv"):
        if row["scope"] == "all" and row["condition"] == "prefix":
            budgets[int(row["budget"])][row["metric"]] = row
    latex_table(tables / "07_budget_sweep.tex", "tab:budget-sweep", "Prefix retention and accuracy across input budgets.",
                ("Input tokens", "Prompts", "Complete", "Partial", "Excluded", r"Accuracy [95\% CI]"),
                [(f"{budget:,}", rows["accuracy"]["n"],
                  *(points(rows[key]["mean"]) for key in ("complete", "partial", "excluded")),
                  effect(rows["accuracy"]).lstrip("+")) for budget, rows in sorted(budgets.items())],
                "Qwen 3B. Rates are percentages and use the same 834 question--language pairs at each budget.")
    retrieval = {r["condition"]: r for r in read_table(out / "retrieval_results.csv") if r["scope"] == "all"}
    latex_table(tables / "08_retrieval.tex", "tab:retrieval", "Retrieval and repair accuracy on the same Qwen 3B sample.",
                ("Condition", "Pairs", r"Accuracy [95\% CI]"),
                [(label, retrieval[key]["n"], effect(retrieval[key]).lstrip("+")) for key, label in
                 (("prefix", "Prefix"), ("placebo_repair", "Placebo"), ("retrieval", "Retrieval"),
                  ("gold_repair", "Repaired"), ("relevant_only", "Relevant passage only"))],
                "Accuracy is in percent. Retrieval and repair use a 2,048-token input cap.")


def main():
    args = parse_arguments()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as work:
        scratch = Path(work)
        archive_hashes = restore_runs(args.results, scratch)
        base = scratch / ARCHIVES["flagship-gemma-repair-rerun.zip"]
        original_sweep = scratch / ARCHIVES["flagship-qwen-sweep-results.zip"] / "qwen-sweep"
        repair_paths = [base / "qwen-repair", base / "gemma-repair",
                        scratch / "qwen7b-repair", scratch / "gemma12b-repair"]
        position = scratch / "qwen7b-position-control"
        natural = scratch / "qwen7b-natural-qa"
        setup = [("qwen-sweep", original_sweep, 5034), *zip(MODEL_LABELS, repair_paths, (2155, 1724, 1724, 1724), strict=True),
                 ("position", position, 1568), ("natural-qa", natural, 640)]
        runs = [(name, *load_run(run, count), run) for name, run, count in setup]
        config = runs[1][1]["config"]
        if runs[0][1]["plan_sha256"] != read_json(base / "flagship_manifest.json")["plan_sha256"]["qwen-sweep"]:
            raise ValueError("The Qwen sweep and repair archives use different flagship plans")
        for run, filename, field in ((position, "position_experiment.py", "position_design_sha256"),
                                     (natural, "natural_replication.py", "design_sha256")):
            if file_hash(run / filename) != read_json(run / "plan_manifest.json")[field]:
                raise ValueError(f"Experiment design checksum differs: {run.name}")
            if file_hash(run / filename) != file_hash(ROOT / "experiments" / filename):
                raise ValueError(f"Local experiment source differs from the archived design: {filename}")
        summary = analyze_replications(base, repair_paths[2:], out)
        analyze_position(position)
        analyze_natural(natural)
        for run, filenames in ((position, ("position_contrasts.csv", "position_format_failures.csv")),
                               (natural, ("natural_contrasts.csv", "natural_quality.csv"))):
            for name in filenames:
                shutil.copy2(run / name, out / name)
        repair = repair_results({name: rows for name, _, rows, _, _ in runs if name in MODEL_LABELS}, config, out)
        sweep_results(runs[0][2], config, out)
        compute = compute_results(runs, out)
        paper_tables(out, repair, compute)
        write_json(out / "summary.json", {**summary, "archive_sha256": archive_hashes,
                                         "complete_rows_by_run": {name: len(rows) for name, _, rows, _, _ in runs}})
    print(f"Saved verified paper tables to {out}")


if __name__ == "__main__":
    main()
