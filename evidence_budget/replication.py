from collections import Counter, defaultdict
from itertools import combinations

from .analysis import interval, load_outcomes, write_csv
from .common import code_hash, environment, file_hash, read_json, write_json, write_rows
from .data import belebele_rows
from .design import load_tokenizer
from .flagship import pair_values, repair_outcomes
from .inference import result_rows
from .prompt import Piece, Prompt, whole


CONDITIONS = {"prefix", "gold_repair", "placebo_repair", "relevant_only"}


def frozen_repair(root):
    manifest = read_json(root / "flagship_manifest.json")
    if (manifest["repair_budget"] != 2048
            or file_hash(root / "repair_coverage.json") != manifest["coverage_sha256"]):
        raise ValueError("Expected the original 2,048-token flagship repair plan")
    for key in ("qwen", "gemma"):
        name = f"{key}-repair"
        path = root / name / "plan_manifest.json"
        if read_json(path)["plan_sha256"] != manifest["plan_sha256"][name]:
            raise ValueError(f"Frozen plan changed: {path}")
    return manifest


def render_pair(original, question, passages, tokenizer, model, budget, slack):
    language = original["prefix"]["language"]
    prompt = Prompt(tokenizer, question["variants"][language])
    source = [whole(key, passages[key][language]) for key in original["prefix"]["candidate_ids"]]
    overhead = prompt.count([])
    unbudgeted = prompt.count(source)
    rendered = []
    for condition, row in sorted(original.items()):
        pieces = []
        for item in row["retained"]:
            text = passages[item["passage_id"]][language]
            piece = Piece(item["passage_id"], text, item["source_start"], item["source_end"])
            if piece.text != row["prompt"][item["prompt_char_start"]:item["prompt_char_end"]]:
                raise ValueError(f"Frozen passage text does not match dataset: {row['id']}")
            pieces.append(piece)
        details = prompt.describe(pieces, row["relevant_id"], row["spans"])
        cap = model["context"] - row["output_limit"]
        if row["budget"] is not None:
            if row["budget"] != budget:
                raise ValueError(f"Unexpected frozen budget: {row['id']}")
            cap = min(cap, budget)
        if details["passage_state"] != row["passage_state"]:
            raise ValueError(f"Evidence retention changed: {row['id']}")
        rendered.append({**row, **details, "prompt_overhead": overhead,
                         "input_cap": cap, "unbudgeted_input_tokens": unbudgeted})
    lengths = {row["condition"]: row["input_tokens"] for row in rendered}
    matched = [length for condition, length in lengths.items() if condition != "relevant_only"]
    over_limit = [row["condition"] for row in rendered if row["input_tokens"] > row["input_cap"]]
    if over_limit:
        return [], {"status": "over_budget", "conditions": over_limit, "input_tokens": lengths}
    if max(matched) - min(matched) > slack:
        return [], {"status": "length_mismatch", "input_tokens": lengths}
    return rendered, {"status": "matched", "input_tokens": lengths}


def build_replication(config, data_root, root, key, out):
    frozen = frozen_repair(root)
    if key not in config["replication_models"]:
        raise ValueError(f"Choose a replication model from {list(config['replication_models'])}")
    if out.exists():
        raise FileExistsError(f"Use a new output directory: {out}")
    source = root / "qwen-repair"
    base = read_json(source / "plan_manifest.json")
    frozen_config = base["config"]
    budget = frozen["repair_budget"]
    slack = frozen_config["flagship"]["length_slack"]
    records, hashes = belebele_rows(frozen_config, data_root / "raw")
    if hashes != base["dataset_manifest"]["belebele"]["integrity"]:
        raise ValueError("Belebele source files differ from the frozen dataset")
    questions = {row["id"]: row for row in records}
    passages = {row["cluster"]: {lang: item["text"] for lang, item in row["variants"].items()}
                for row in records}
    groups = defaultdict(dict)
    for row in result_rows(source):
        if row["status"] != "ready" or row["condition"] not in CONDITIONS:
            continue
        pair = (row["example_id"], row["language"])
        if row["condition"] in groups[pair]:
            raise ValueError(f"Duplicate frozen condition for {pair}")
        groups[pair][row["condition"]] = row
    model = config["replication_models"][key]
    tokenizer = load_tokenizer(model)
    planned, eligibility = [], []
    for (example_id, language), original in sorted(groups.items()):
        if set(original) != CONDITIONS:
            raise ValueError(f"Incomplete frozen pair: {example_id}/{language}")
        rows, status = render_pair(original, questions[example_id], passages, tokenizer, model, budget, slack)
        planned.extend(rows)
        eligibility.append({"example_id": example_id, "language": language, **status})
    counts = {language: dict(Counter(row["status"] for row in eligibility if row["language"] == language))
              for language in frozen_config["languages"]}
    audit = {"repair_budget": budget, "length_slack": slack, "coverage": counts,
             "eligible_pairs": len(planned) // len(CONDITIONS), "eligibility": eligibility}
    write_json(out / "replication_coverage.json", audit)
    minimum = frozen_config["flagship"]["minimum_pairs_per_language"]
    if any(count.get("matched", 0) < minimum for count in counts.values()):
        raise ValueError(f"Replication coverage below {minimum} pairs for a language; "
                         f"see {out / 'replication_coverage.json'}")
    path = out / "plan.jsonl"
    write_rows(path, planned)
    row_counts = Counter("/".join(str(row[field]) for field in
                                 ("dataset", "language", "condition", "budget", "order_seed", "status"))
                         for row in planned)
    write_json(out / "plan_manifest.json", {
        **base, "profile": "repair_replication", "model": model, "model_key": key,
        "retrieval_enabled": False, "retrieval_device": None, "retrieval": None,
        "source_plan_sha256": base["plan_sha256"], "repair_budget": budget,
        "plan_sha256": file_hash(path), "row_counts": dict(row_counts), "code_sha256": code_hash(),
        "environment": environment(), "coverage_sha256": file_hash(out / "replication_coverage.json"),
    })
    return {key: audit[key] for key in ("repair_budget", "eligible_pairs", "coverage")}


def analyze_replications(root, replication_paths, out):
    frozen = frozen_repair(root)
    reference = {key: repair_outcomes(root / f"{key}-repair")[1] for key in ("qwen", "gemma")}
    base = read_json(root / "qwen-repair" / "plan_manifest.json")
    config = base["config"]
    if reference["qwen"].keys() != reference["gemma"].keys():
        raise ValueError("Frozen model pair sets differ")
    for path in replication_paths:
        manifest, rows, _ = load_outcomes(path, False)
        key = manifest["model_key"]
        if (key in reference or manifest["profile"] != "repair_replication"
                or manifest["source_plan_sha256"] != frozen["plan_sha256"]["qwen-repair"]
                or file_hash(path / "replication_coverage.json") != manifest["coverage_sha256"]):
            raise ValueError(f"Invalid replication run: {path}")
        groups = defaultdict(dict)
        quality = defaultdict(Counter)
        for row in rows:
            pair = (row["example_id"], row["language"])
            if pair not in reference["qwen"] or row["condition"] in groups[pair]:
                raise ValueError(f"Unexpected replication row: {row['id']}")
            groups[pair][row["condition"]] = row
            quality[(row["language"], row["condition"])][row["format_failure"]] += 1
        if any(set(group) != CONDITIONS for group in groups.values()):
            raise ValueError(f"Incomplete repair conditions: {path}")
        if any(counts[False] == 0 for counts in quality.values()):
            raise ValueError(f"At least one language-condition group has no valid answers: {path}")
        reference[key] = groups

    shared = set.intersection(*(set(groups) for groups in reference.values()))
    coverage = Counter(lang for _, lang in shared)
    minimum = config["flagship"]["minimum_pairs_per_language"]
    if any(coverage[lang] < minimum for lang in config["languages"]):
        raise ValueError(f"Shared coverage below {minimum} pairs for a language: {dict(coverage)}")
    values = defaultdict(list)
    for pair in sorted(shared):
        _, lang = pair
        anchor = reference["qwen"][pair]
        effects = {}
        for key, groups in reference.items():
            scores = groups[pair]
            for condition in CONDITIONS:
                for field in ("repair_id", "shared_layout_id", "cluster", "available"):
                    if scores[condition].get(field) != anchor[condition].get(field):
                        raise ValueError(f"Frozen repair content differs for {pair}/{condition}/{field}")
            effects[key] = pair_values({condition: scores[condition] for condition in CONDITIONS})
        for a, b in combinations(reference, 2):
            effects[f"{a}_minus_{b}"] = {contrast: value - effects[b][contrast]
                                        for contrast, value in effects[a].items()}
        for key, contrasts in effects.items():
            for contrast, value in contrasts.items():
                for language in ("all", lang):
                    values[(key, language, contrast)].append((anchor["prefix"]["cluster"], value))
    results = [{"model": key, "language": language, "contrast": contrast,
                **interval(group, config["bootstrap_draws"], config["seed"])}
               for (key, language, contrast), group in sorted(values.items())]
    write_csv(out / "repair_contrasts.csv", results)
    summary = {"shared_pairs": len(shared), "shared_pairs_by_language": dict(coverage),
               "available_pairs_by_model": {key: len(groups) for key, groups in reference.items()},
               "repair_budget": frozen["repair_budget"]}
    write_json(out / "summary.json", summary)
    return summary
