import argparse
from collections import defaultdict
from pathlib import Path

from evidence_budget.analysis import interval, load_outcomes, primary_measure, write_csv
from evidence_budget.common import code_hash, environment, file_hash, read_json, stable_id, write_json, write_rows
from evidence_budget.data import belebele_rows
from evidence_budget.design import load_tokenizer, measurement
from evidence_budget.inference import Runner, result_rows
from evidence_budget.prompt import Prompt, whole
from evidence_budget.replication import frozen_repair
from evidence_budget.selection import Candidates


SLOTS = {"early": 0, "middle": 1, "late": 2}
CELLS = tuple(f"{kind}_{slot}" for kind in ("gold", "placebo") for slot in SLOTS)
BUDGET = 2048
LENGTH_SLACK = 64
TARGET = 32
SEED = 42


def layouts(question, pool, tokenizer):
    distractors, rejected = pool.select(question, 28, SEED, SEED)
    languages = list(question["variants"])
    gold = question["cluster"]
    prompts = {lang: Prompt(tokenizer, question["variants"][lang]) for lang in languages}
    screen = distractors[:10]
    lengths = {key: max(len(prompt.encode(pool.pool[key][lang])["input_ids"])
                        for lang, prompt in prompts.items()) for key in screen}
    short_background = set(sorted(screen, key=lengths.__getitem__)[:2])
    background = [key for key in screen if key in short_background]
    backgrounds = {lang: [whole(key, pool.pool[key][lang]) for key in background] for lang in languages}
    gold_pieces = {lang: whole(gold, pool.pool[gold][lang]) for lang in languages}
    gold_lengths = {lang: len(prompts[lang].encode(piece.text)["input_ids"])
                    for lang, piece in gold_pieces.items()}

    for placebo in (key for key in distractors if key not in short_background):
        placebo_pieces = {lang: whole(placebo, pool.pool[placebo][lang]) for lang in languages}
        if any(abs(len(prompts[lang].encode(piece.text)["input_ids"]) - gold_lengths[lang]) > LENGTH_SLACK
               for lang, piece in placebo_pieces.items()):
            continue
        choices = {}
        for lang in languages:
            prompt = prompts[lang]
            conditions = {}
            for kind, replacement in (("gold", gold_pieces[lang]), ("placebo", placebo_pieces[lang])):
                for slot, index in SLOTS.items():
                    pieces = list(backgrounds[lang])
                    pieces.insert(index, replacement)
                    conditions[f"{kind}_{slot}"] = (pieces, index)
            counts = [prompt.count(pieces) for pieces, _ in conditions.values()]
            if max(counts) > BUDGET or max(counts) - min(counts) > LENGTH_SLACK:
                break
            distances = {}
            for condition, (pieces, index) in conditions.items():
                marks = prompt.describe(pieces, gold, [])["retained"]
                first, last = marks[0]["token_start"], marks[-1]["token_end"]
                focal = marks[index]
                midpoint = (focal["token_start"] + focal["token_end"]) / 2
                distances[condition] = (midpoint - first) / (last - first)
            if not all(distances[f"{kind}_early"] <= .25
                       and .30 <= distances[f"{kind}_middle"] <= .70
                       and distances[f"{kind}_late"] >= .75 for kind in ("gold", "placebo")):
                break
            choices[lang] = (prompt, conditions, distances, gold_pieces[lang])
        if len(choices) == len(languages):
            return background, placebo, rejected, choices
    return None


def plan(base, data_root, config_path, out):
    import yaml

    frozen = frozen_repair(base)
    if out.exists():
        raise FileExistsError(out)
    reference = read_json(base / "qwen-repair" / "plan_manifest.json")
    previous = read_json(base / "repair_coverage.json")
    used_ids = {row["example_id"] for row in previous["eligibility"]}
    config = reference["config"]
    records, hashes = belebele_rows(config, data_root / "raw")
    if hashes != reference["dataset_manifest"]["belebele"]["integrity"]:
        raise ValueError("Belebele source files differ from the frozen data")
    seen_clusters = {row["cluster"] for row in records if row["id"] in used_ids}
    if not used_ids <= {row["id"] for row in records}:
        raise ValueError("Prior example IDs are absent from the prepared data")
    ranked = sorted(records, key=lambda row: stable_id("position-v1", SEED, row["id"]))
    pool = Candidates(records)
    model = yaml.safe_load(config_path.read_text(encoding="utf-8"))["replication_models"]["qwen7b"]
    tokenizer = load_tokenizer(model)
    attempts, predictions, selected = [], [], set()
    for question in ranked:
        cluster = question["cluster"]
        if cluster in seen_clusters or cluster in selected:
            continue
        if int(stable_id(SEED, cluster)[:8], 16) % 5 == 0:
            continue
        matched = layouts(question, pool, tokenizer)
        attempts.append({"example_id": question["id"], "cluster": cluster, "eligible": matched is not None})
        if matched is None:
            continue
        background, placebo, rejected, choices = matched
        for lang, (prompt, conditions, distances, gold) in choices.items():
            for condition, (pieces, index) in {**conditions, "relevant_only": ([gold], 0)}.items():
                row = measurement(
                    question, lang, prompt, pieces, condition,
                    BUDGET if condition in CELLS else None, SEED, model, config,
                    [*background, gold.passage_id, placebo], gold.passage_id,
                    extra={"background_ids": background, "placebo_id": placebo,
                           "focal_index": index, "focal_midpoint": distances.get(condition),
                           "distractor_rejections": rejected},
                )
                if row["status"] != "ready" or (
                    (condition.startswith("placebo")) != (row["passage_state"] == "absent")
                ) or row["passage_state"] == "partial":
                    raise ValueError(f"Evidence verification failed for {row['id']}")
                predictions.append({"kind": "evaluation", **row,
                                    "unbudgeted_input_tokens": row["input_tokens"]})
        selected.add(cluster)
        print(f"Matched source passages: {len(selected)}/{TARGET}", flush=True)
        if len(selected) == TARGET:
            break
    if len(selected) != TARGET:
        raise RuntimeError(f"Only {len(selected)} sources met the preset matching criteria")
    path = out / "plan.jsonl"
    write_rows(path, predictions)
    audit = {"selected_sources": sorted(selected), "attempts": attempts,
             "excluded_flagship_sources": len(seen_clusters), "seed": SEED,
             "length_slack": LENGTH_SLACK, "budget": BUDGET, "languages": config["languages"],
             "expected_rows": len(predictions)}
    write_json(out / "position_coverage.json", audit)
    write_json(out / "plan_manifest.json", {
        "model": model, "model_key": "qwen7b", "profile": "position_control",
        "config": config, "plan_sha256": file_hash(path), "retrieval_enabled": False,
        "code_sha256": code_hash(), "environment": environment(),
        "position_design_sha256": file_hash(Path(__file__)),
        "baseline_coverage_sha256": frozen["coverage_sha256"],
        "coverage_sha256": file_hash(out / "position_coverage.json"),
        "dataset_manifest": reference["dataset_manifest"],
    })
    print(f"Frozen {len(predictions)} rows across {len(selected)} sources and {len(config['languages'])} languages")


def smoke(out):
    spec = read_json(out / "plan_manifest.json")
    groups = {}
    for row in result_rows(out):
        key = (row["language"], row["condition"].split("_")[0])
        if row["condition"] in CELLS and (key not in groups or row["input_tokens"] > groups[key]["input_tokens"]):
            groups[key] = row
    runner = Runner(spec["model"], "cuda:0", "sdpa", 512)
    trials = [{**runner.run(row, benchmark=True), "language": row["language"], "condition": row["condition"]}
              for key, row in sorted(groups.items())]
    labels = {"A", "B", "C", "D"}
    valid = sum(row["prediction"] in labels for row in trials)
    passed = (len(trials) == 2 * len(spec["config"]["languages"]) and all(row["output"].strip() for row in trials)
              and 4 * valid >= 3 * len(trials))
    result = {"trials": trials, "valid": valid, "passed": passed, "hardware": runner.identity,
              "plan_sha256": spec["plan_sha256"]}
    write_json(out / "position_smoke.json", result)
    print(f"{valid}/{len(trials)} valid answers")
    if not passed:
        raise RuntimeError("Position GPU smoke failed. Inspect position_smoke.json")
    seconds = max(row["end_to_end_model_seconds"] for row in trials)
    peak = max(row["reserved_peak_bytes"] for row in trials)
    count = read_json(out / "position_coverage.json")["expected_rows"]
    print(f"PASS · {peak / 2**30:.2f} GiB peak reserved · {count * seconds / 3600:.2f} hours at slowest probe rate")


def analyze(out):
    spec, outcomes, _ = load_outcomes(out, False)
    groups = defaultdict(dict)
    for row in outcomes:
        pair = row["cluster"], row["language"]
        if row["condition"] in groups[pair]:
            raise ValueError(f"Repeated condition: {pair}")
        groups[pair][row["condition"]] = row
    scores = defaultdict(list)
    quality = defaultdict(lambda: [0, 0])
    for (cluster, language), rows in groups.items():
        if set(rows) != {*CELLS, "relevant_only"}:
            raise ValueError(f"Incomplete position comparison: {cluster}/{language}")
        accuracy = {key: primary_measure(row) for key, row in rows.items()}
        gaps = {slot: accuracy[f"gold_{slot}"] - accuracy[f"placebo_{slot}"] for slot in SLOTS}
        position = (accuracy["gold_early"] + accuracy["gold_late"]) / 2 - accuracy["gold_middle"]
        contrasts = {**accuracy, **{f"repair_{slot}": value for slot, value in gaps.items()},
                     "repair_edges_minus_middle": (gaps["early"] + gaps["late"]) / 2 - gaps["middle"],
                     "gold_edges_minus_middle": position}
        for scope in ("all", language):
            for key, value in contrasts.items():
                scores[scope, key].append((cluster, value))
        for key, row in rows.items():
            quality[language, key][0] += 1
            quality[language, key][1] += row["format_failure"]
    report = [{"language": lang, "contrast": name, **interval(values, spec["config"]["bootstrap_draws"], SEED)}
              for (lang, name), values in sorted(scores.items())]
    write_csv(out / "position_contrasts.csv", report)
    write_csv(out / "position_format_failures.csv", [
        {"language": lang, "condition": condition, "predictions": count, "format_failures": invalid}
        for (lang, condition), (count, invalid) in sorted(quality.items())
    ])
    for row in report:
        if row["language"] == "all" and row["contrast"] in {"repair_edges_minus_middle", "gold_edges_minus_middle"}:
            print(f"{row['contrast']}: {100 * row['mean']:+.1f} pp "
                  f"[{100 * row['lo']:+.1f}, {100 * row['hi']:+.1f}]")


parser = argparse.ArgumentParser()
parser.add_argument("stage", choices=["plan", "smoke", "analyze"])
parser.add_argument("--run", type=Path, required=True)
parser.add_argument("--base", type=Path)
parser.add_argument("--data-root", type=Path)
parser.add_argument("--config", type=Path)
if __name__ == "__main__":
    args = parser.parse_args()
    if args.stage == "plan":
        plan(args.base, args.data_root, args.config, args.run)
    elif args.stage == "smoke":
        smoke(args.run)
    else:
        analyze(args.run)
