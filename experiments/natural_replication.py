import argparse
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from evidence_budget.analysis import interval, load_outcomes, write_csv
from evidence_budget.common import code_hash, environment, file_hash, read_json, stable_id, write_json, write_rows
from evidence_budget.data import mlqa_rows, tydi_rows
from evidence_budget.design import load_tokenizer, measurement
from evidence_budget.inference import Runner, result_rows
from evidence_budget.prompt import Prompt, prefix, span_window, whole


CONDITIONS = {"same_complete", "prefix", "oracle_span_window", "question_only"}
BUDGETS = {"mlqa": 256, "tydi": 192}
LIMIT_PER_STRATUM = 16
LENGTH_SLACK = 24
SEED = 42


def construct(row, tokenizer, model, config):
    budget = BUDGETS[row["dataset"]]
    outcomes = []
    retention = {}
    for language, item in row["variants"].items():
        prompt = Prompt(tokenizer, item)
        piece = whole(row["id"], item["text"])
        full = prompt.count([piece])
        if full <= budget:
            return None, None, "context_fits"
        if prompt.count([]) >= budget:
            return None, None, "question_over_budget"
        head = prefix(prompt, [piece], budget)
        anchored = span_window(prompt, piece, item["spans"], budget)
        if not head or not anchored:
            return None, None, "window_infeasible"
        if abs(prompt.count(head) - prompt.count(anchored)) > LENGTH_SLACK:
            return None, None, "windows_not_length_matched"
        for condition, pieces in (("same_complete", [piece]), ("prefix", head),
                                  ("oracle_span_window", anchored), ("question_only", [])):
            limit = budget if condition in {"prefix", "oracle_span_window"} else None
            result = measurement(row, language, prompt, pieces, condition, limit, SEED, model,
                                 config, [row["id"]], row["id"],
                                 extra={"unbudgeted_input_tokens": full})
            if result["status"] != "ready":
                return None, None, "model_context_infeasible"
            if condition in {"same_complete", "oracle_span_window"} and not result["answer_span_retained"]:
                raise ValueError(f"Annotated answer missing from {condition}: {result['id']}")
            if condition == "prefix":
                retention[language] = "retained" if result["answer_span_retained"] else "excluded"
            outcomes.append({"kind": "evaluation", **result})
    stratum = "/".join(retention[language] for language in sorted(retention))
    return outcomes, stratum, "eligible"


def plan(config_path, data_root, out):
    if out.exists():
        raise FileExistsError(out)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["output_tokens"] = {**config["output_tokens"], "mlqa": 32, "tydi": 32}
    model = config["replication_models"]["qwen7b"]
    tokenizer = load_tokenizer(model)
    mlqa, mlqa_meta = mlqa_rows(data_root / "raw")
    tydi, tydi_meta = tydi_rows(config, data_root / "raw")
    mlqa_dev = {row["cluster"] for row in mlqa if row["split"] == "dev"}
    sources = {
        "mlqa": [row for row in mlqa if row["split"] == "test" and row["cluster"] not in mlqa_dev],
        "tydi": [row for row in tydi if "ben_Beng" in row["variants"]
                 and int(stable_id(SEED, row["cluster"])[:8], 16) % 5 != 0],
    }
    all_rows, report = [], {}
    for dataset, rows in sources.items():
        counts, chosen = Counter(), Counter()
        selected_clusters = Counter()
        screened = []
        for rank, row in enumerate(sorted(rows, key=lambda item: stable_id("natural-v1", SEED, item["id"])), 1):
            outcomes, stratum, status = construct(row, tokenizer, model, config)
            counts[stratum or status] += 1
            selected = bool(outcomes and chosen[stratum] < LIMIT_PER_STRATUM
                            and selected_clusters[stratum, row["cluster"]] < 2)
            if selected:
                all_rows.extend(outcomes)
                chosen[stratum] += 1
                selected_clusters[stratum, row["cluster"]] += 1
            screened.append({"example_id": row["id"], "cluster": row["cluster"],
                             "status": status, "stratum": stratum, "selected": selected})
            if rank % 500 == 0:
                print(f"{dataset}: screened {rank}/{len(rows)} questions", flush=True)
        required = ("excluded/excluded", "retained/retained") if dataset == "mlqa" else ("excluded", "retained")
        if any(chosen[key] < 8 for key in required):
            raise ValueError(f"{dataset}: too few shared retained or excluded examples at the preset budget: "
                             f"{dict(chosen)}. No plan was frozen.")
        report[dataset] = {"budget": BUDGETS[dataset], "screened": len(rows), "counts": dict(counts),
                           "selected": dict(chosen), "eligibility": screened}
        print(f"{dataset}: {dict(chosen)} selected")
    coverage = out / "natural_coverage.json"
    write_json(coverage, {"length_slack": LENGTH_SLACK, "expected_rows": len(all_rows), "datasets": report})
    path = out / "plan.jsonl"
    write_rows(path, all_rows)
    write_json(out / "plan_manifest.json", {
        "model": model, "model_key": "qwen7b", "profile": "natural_replication", "config": config,
        "plan_sha256": file_hash(path), "coverage_sha256": file_hash(coverage), "retrieval_enabled": False,
        "design_sha256": file_hash(Path(__file__)), "code_sha256": code_hash(), "environment": environment(),
        "dataset_manifest": {"mlqa": mlqa_meta, "tydi": tydi_meta, "tydi_revision": config["tydi_revision"]},
    })


def smoke(out):
    spec = read_json(out / "plan_manifest.json")
    groups = {}
    for row in result_rows(out):
        key = row["dataset"], row["language"], row["condition"]
        if key not in groups or row["input_tokens"] > groups[key]["input_tokens"]:
            groups[key] = row
    runner = Runner(spec["model"], "cuda:0", "sdpa", 512)
    trials = [{**runner.run(row, benchmark=True), "dataset": row["dataset"], "language": row["language"],
               "condition": row["condition"]} for _, row in sorted(groups.items())]
    passed = len(trials) == 12 and all(
        row["output"].strip() for row in trials if row["condition"] in {"same_complete", "oracle_span_window"}
    )
    write_json(out / "natural_smoke.json", {
        "trials": trials, "passed": passed, "plan_sha256": spec["plan_sha256"], "hardware": runner.identity,
    })
    if not passed:
        raise RuntimeError("Natural QA smoke test failed. Inspect natural_smoke.json.")
    n = read_json(out / "natural_coverage.json")["expected_rows"]
    seconds = max(row["end_to_end_model_seconds"] for row in trials)
    memory = max(row["reserved_peak_bytes"] for row in trials)
    print(f"PASS · {memory / 2**30:.2f} GiB peak reserved · {n * seconds / 3600:.2f} hours at slowest probe rate")


def analyze(out):
    manifest, outcomes, _ = load_outcomes(out, False)
    groups = defaultdict(dict)
    for row in outcomes:
        identity = row["dataset"], row["example_id"], row["language"]
        if row["condition"] in groups[identity]:
            raise ValueError(f"Duplicate natural condition: {identity}")
        groups[identity][row["condition"]] = row
    results = defaultdict(list)
    mlqa = defaultdict(dict)
    quality = Counter()
    for (dataset, example, language), rows in groups.items():
        if set(rows) != CONDITIONS:
            raise ValueError(f"Missing natural conditions: {example}/{language}")
        anchor = rows["prefix"]
        state = "retained" if anchor["available"] else "excluded"
        for metric in ("exact_match", "f1"):
            scores = {key: row["scores"][metric] for key, row in rows.items()}
            repair = scores["oracle_span_window"] - scores["prefix"]
            for contrast, value in {**scores, "oracle_minus_prefix": repair,
                                    "full_minus_oracle": scores["same_complete"] - scores["oracle_span_window"]}.items():
                results[dataset, language, state, metric, contrast].append((anchor["cluster"], value))
            if dataset == "mlqa":
                mlqa[example, metric][language] = (state, repair, anchor["cluster"])
        for name, row in rows.items():
            quality[dataset, language, name, "total"] += 1
            quality[dataset, language, name, "empty"] += row["format_failure"]
            quality[dataset, language, name, "hit_cap"] += row["generation_hit_cap"]
    for (_, metric), pair in mlqa.items():
        english, hindi = (pair[key] for key in ("eng_Latn", "hin_Deva"))
        if english[0] == hindi[0]:
            results["mlqa", "hin_Deva_minus_eng_Latn", english[0], metric, "oracle_minus_prefix"].append(
                (english[2], hindi[1] - english[1])
            )
    summary = [{"dataset": dataset, "language": language, "prefix_answer_span": state,
                "metric": metric, "contrast": contrast, **interval(values, manifest["config"]["bootstrap_draws"], SEED)}
               for (dataset, language, state, metric, contrast), values in sorted(results.items())]
    write_csv(out / "natural_contrasts.csv", summary)
    write_csv(out / "natural_quality.csv", [
        {"dataset": dataset, "language": language, "condition": condition, "diagnostic": key, "count": value}
        for (dataset, language, condition, key), value in sorted(quality.items())
    ])
    for row in summary:
        if row["contrast"] == "oracle_minus_prefix" and row["metric"] == "f1" and row["prefix_answer_span"] == "excluded":
            print(f"{row['dataset']} {row['language']}: {100 * row['mean']:+.1f} F1 points "
                  f"[{100 * row['lo']:+.1f}, {100 * row['hi']:+.1f}], n={row['n']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["plan", "smoke", "analyze"])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--data-root", type=Path)
    args = parser.parse_args()
    if args.stage == "plan":
        plan(args.config, args.data_root, args.run)
    elif args.stage == "smoke":
        smoke(args.run)
    else:
        analyze(args.run)
