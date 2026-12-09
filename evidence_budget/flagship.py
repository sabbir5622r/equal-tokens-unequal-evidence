from collections import Counter, defaultdict

from .analysis import interval, load_outcomes, primary_measure, write_csv
from .common import code_hash, environment, file_hash, read_json, stable_id, write_json, write_rows
from .data import prepared_data, sample_rows
from .design import load_tokenizer, measurement, positioned
from .prompt import Piece, Prompt, pack_ranked, prefix, whole
from .selection import Candidates, Retriever


def passage_signature(pieces):
    return [[piece.passage_id, piece.left, piece.right] for piece in pieces]


def prompt_lengths(prompts, pieces):
    return {key: prompt.count(pieces) for key, prompt in prompts.items()}


def placebo_pieces(candidates, prompt, target):
    for piece in candidates:
        offsets = prompt.encode(piece.text, offsets=True)["offset_mapping"]
        endings = sorted({right for left, right in offsets if left < right})
        if not endings:
            continue
        start = min(target, len(endings)) - 1
        bounds = {piece.right, *(piece.left + endings[i]
                                 for i in range(max(0, start - 12), min(len(endings), start + 13), 4))}
        for right in sorted(bounds):
            yield Piece(piece.passage_id, piece.source, piece.left, right)


def repair_pair(prompts, kept, gold, alternatives, budget, slack):
    if not kept:
        return "empty_prefix", None
    prefix_lengths = prompt_lengths(prompts, kept)
    if any(length > budget for length in prefix_lengths.values()):
        return "shared_prefix_over_budget", None
    if any(piece == gold for piece in kept):
        return "gold_already_complete", None
    anchor = next(iter(prompts.values()))
    target = len(anchor.encode(gold.text)["input_ids"])
    choices = None
    partial_slot = next((i for i, piece in enumerate(kept) if piece.passage_id == gold.passage_id), None)
    for width in range(1, len(kept)):
        starts = range(len(kept) - width + 1)
        if partial_slot is not None:
            starts = range(max(0, partial_slot - width + 1), min(partial_slot, len(kept) - width) + 1)
        for start in starts:
            end = start + width
            before, after = kept[:start], kept[end:]
            gold_layout = [*before, gold, *after]
            gold_lengths = prompt_lengths(prompts, gold_layout)
            if any(length > budget for length in gold_lengths.values()):
                continue
            if any(abs(gold_lengths[key] - length) > slack for key, length in prefix_lengths.items()):
                continue
            if choices is None:
                choices = sorted(placebo_pieces(alternatives, anchor, target),
                                 key=lambda piece: abs(len(anchor.encode(piece.text)["input_ids"]) - target))
            for placebo in choices:
                placebo_layout = [*before, placebo, *after]
                placebo_lengths = prompt_lengths(prompts, placebo_layout)
                gaps = [abs(length - gold_lengths[key]) for key, length in placebo_lengths.items()]
                if max(gaps) > slack or any(length > budget for length in placebo_lengths.values()):
                    continue
                if any(abs(length - prefix_lengths[key]) > slack for key, length in placebo_lengths.items()):
                    continue
                return "matched", {"gold_repair": gold_layout, "placebo_repair": placebo_layout,
                                   "repair_slot": [start, end], "prefix": kept}
    return "no_length_matched_repair", None


def build_candidates(config, data_root, tokenizers):
    records = next(rows for dataset, rows in prepared_data(data_root, config["languages"]) if dataset == "belebele")
    sample, stats = sample_rows(records, "belebele", "flagship", config)
    pool = Candidates([row for row in records
                       if int(stable_id(config["seed"], row["cluster"])[:8], 16) % 5 != 0])
    options = config["flagship"]
    outcome = []
    for index, row in enumerate(sample, 1):
        gold_id = row["cluster"]
        ids, rejected = pool.select(row, options["candidate_count"], config["seed"], config["seed"])
        ids.sort(key=lambda key: stable_id("flagship_order", config["seed"], row["id"], key))
        prompts = {(key, lang): Prompt(tokenizer, item) for key, tokenizer in tokenizers.items()
                   for lang, item in row["variants"].items()}
        placement = ("middle", "late")[int(stable_id("flagship_placement", row["id"])[0], 16) % 2]
        layout = positioned(ids, gold_id, placement)
        for lang in config["languages"]:
            prompt_set = {key: prompts[(key, lang)] for key in tokenizers}
            gold = whole(gold_id, pool.pool[gold_id][lang])
            source = [whole(key, pool.pool[key][lang]) for key in layout]
            prefixes = {}
            repairs = {}
            for budget in config["budgets"]["belebele"]:
                anchor = prompt_set[options["models"][0]]
                if anchor.count([]) > budget:
                    prefixes[budget] = None
                    if budget in options["repair_budgets"]:
                        repairs[budget] = ("question_over_budget", None)
                    continue
                kept = prefix(anchor, source, budget)
                prefixes[budget] = kept
                if budget in options["repair_budgets"]:
                    used = {piece.passage_id for piece in kept}
                    alternatives = [whole(key, pool.pool[key][lang]) for key in ids if key not in used]
                    repairs[budget] = repair_pair(prompt_set, kept, gold, alternatives, budget, options["length_slack"])
            outcome.append({"row": row, "language": lang, "gold": gold, "source": source,
                            "candidate_ids": layout, "rejected": rejected, "prompts": prompt_set, "placement": placement,
                            "prefixes": prefixes, "repairs": repairs})
        if index % 10 == 0 or index == len(sample):
            print(f"CPU matching {index}/{len(sample)} aligned questions", flush=True)
    return outcome, stats, pool


def coverage_table(cases, budgets, languages):
    return {budget: {lang: dict(Counter(case["repairs"][budget][0] for case in cases
                                        if case["language"] == lang))
                     for lang in languages} for budget in budgets}


def select_budget(coverage, minimum):
    return next((budget for budget, languages in coverage.items()
                 if all(counts.get("matched", 0) >= minimum for counts in languages.values())), None)


def render_stage(case, stage, key, config, budget, retriever=None):
    row, lang = case["row"], case["language"]
    prompt = case["prompts"][key]
    model = config["models"][key]
    gold = case["gold"]
    common = {"unbudgeted_input_tokens": prompt.count(case["source"]),
              "distractor_rejections": case["rejected"], "source_placement": case["placement"]}
    order = config["seed"]
    if stage == "sweep":
        conditions = [("question_only", None, []), ("relevant_only", None, [gold])]
        conditions.extend(("prefix", limit, pieces) for limit, pieces in case["prefixes"].items())
    else:
        status, pair = case["repairs"][budget]
        if status != "matched":
            return
        repair_id = stable_id(row["id"], lang, budget, *(passage_signature(pair[label])
                              for label in ("prefix", "gold_repair", "placebo_repair")))
        common.update(repair_id=repair_id, repair_slot=pair["repair_slot"],
                      anchor_passage_state="partial" if any(p.passage_id == gold.passage_id for p in pair["prefix"])
                      else "absent")
        conditions = [("relevant_only", None, [gold])]
        conditions.extend((label, budget, pair[label]) for label in ("prefix", "gold_repair", "placebo_repair"))
        if retriever is not None:
            ranks, seconds = retriever.rank(lang, row["variants"][lang]["question"], case["candidate_ids"])
            packed = pack_ranked(prompt, case["source"], ranks, budget)
            yield measurement(row, lang, prompt, packed, "retrieval", budget, order, model, config,
                              case["candidate_ids"], gold.passage_id, seconds, common)
    for condition, limit, pieces in conditions:
        extra = common
        if stage == "repair" and limit is not None:
            extra = {**common, "shared_layout_id": stable_id(passage_signature(pieces))}
        yield measurement(row, lang, prompt, pieces, condition, limit, order, model, config,
                          case["candidate_ids"], gold.passage_id, extra=extra)


def build_flagship(config, data_root, out, audit_only, device):
    options = config["flagship"]
    if (options["models"] != ["qwen", "gemma"] or
            options["repair_budgets"] != sorted(set(options["repair_budgets"])) or
            not options["repair_budgets"] or
            not set(options["repair_budgets"]) <= set(config["budgets"]["belebele"]) or
            not 1 <= options["minimum_pairs_per_language"] <= config["profiles"]["flagship"]["belebele"] or
            options["length_slack"] < 0 or options["candidate_count"] < 3):
        raise ValueError("Invalid flagship model, budget, coverage or matching settings")
    if (out / "flagship_manifest.json").exists():
        raise FileExistsError(f"Use a new output directory: {out}")
    if not audit_only and any((out / name / "plan.jsonl").exists()
                              for name in ("qwen-sweep", "qwen-repair", "gemma-repair")):
        raise FileExistsError(f"Existing plan found in {out}")
    tokenizers = {key: load_tokenizer(config["models"][key]) for key in options["models"]}
    cases, stats, pool = build_candidates(config, data_root, tokenizers)
    coverage = coverage_table(cases, options["repair_budgets"], config["languages"])
    budget = select_budget(coverage, options["minimum_pairs_per_language"])
    audit = {"coverage": coverage, "chosen_budget": budget, "minimum_pairs_per_language":
             options["minimum_pairs_per_language"], "length_slack": options["length_slack"], "samples": stats,
             "eligibility": [{"example_id": case["row"]["id"], "language": case["language"],
                              "source_placement": case["placement"], "status": {b: status for b, (status, _) in case["repairs"].items()}}
                             for case in cases]}
    write_json(out / "repair_coverage.json", audit)
    if audit_only:
        return {"coverage": coverage, "chosen_budget": budget, "samples": stats}
    if budget is None:
        raise ValueError(f"No budget met the pair coverage requirement. See {out / 'repair_coverage.json'}")
    spec = config["retriever"]
    retriever = Retriever(spec["id"], spec["revision"], device)
    retrieval_stats = retriever.build(pool)
    sources = read_json(data_root / "prepared" / "manifest.json")
    plan_paths = {}
    plan_hashes = {}
    stages = [(options["models"][0], "sweep"), *((key, "repair") for key in options["models"])]
    for key, stage in stages:
        name = f"{key}-{stage}"
        destination = out / name
        use_retrieval = stage == "repair" and key == options["models"][0]
        counts = Counter()

        def records():
            for case in cases:
                for row in render_stage(case, stage, key, config, budget, retriever if use_retrieval else None):
                    counts["/".join(str(row[f]) for f in
                                    ("dataset", "language", "condition", "budget", "order_seed", "status"))] += 1
                    yield {"kind": "evaluation", **row}

        path = destination / "plan.jsonl"
        write_rows(path, records())
        plan_hashes[name] = file_hash(path)
        write_json(destination / "plan_manifest.json", {
            "profile": "flagship", "model": config["models"][key], "model_key": key, "config": config,
            "stage": stage, "dataset_manifest": sources, "retrieval_enabled": use_retrieval,
            "retrieval_device": device if use_retrieval else None,
            "retrieval": retrieval_stats if use_retrieval else None, "repair_budget": budget,
            "row_counts": dict(counts), "plan_sha256": plan_hashes[name], "code_sha256": code_hash(),
            "environment": environment(), "samples": {"belebele": stats}})
        plan_paths[name] = str(destination)
    write_json(out / "flagship_manifest.json", {"repair_budget": budget, "plan_sha256": plan_hashes,
                                               "coverage_sha256": file_hash(out / "repair_coverage.json")})
    return {"chosen_budget": budget, "runs": plan_paths, "coverage": coverage}


def repair_outcomes(run):
    manifest, rows, _ = load_outcomes(run, False)
    if manifest["profile"] != "flagship" or manifest["stage"] != "repair":
        raise ValueError(f"Expected a complete flagship repair run: {run}")
    cases = defaultdict(dict)
    for row in rows:
        cases[(row["example_id"], row["language"])][row["condition"]] = row
    return manifest, cases


def pair_values(rows):
    def score(name):
        return primary_measure(rows[name])
    values = {"gold_minus_placebo": score("gold_repair") - score("placebo_repair"),
              "gold_minus_prefix": score("gold_repair") - score("prefix"),
              "relevant_only_minus_gold": score("relevant_only") - score("gold_repair")}
    if "retrieval" in rows:
        values["retrieval_minus_prefix"] = score("retrieval") - score("prefix")
    return values


def analyze_flagship(out):
    frozen = read_json(out / "flagship_manifest.json")
    if file_hash(out / "repair_coverage.json") != frozen["coverage_sha256"]:
        raise ValueError("Frozen coverage report changed")
    runs = {}
    for name, fingerprint in frozen["plan_sha256"].items():
        if not name.endswith("-repair"):
            continue
        manifest, groups = repair_outcomes(out / name)
        if manifest["plan_sha256"] != fingerprint:
            raise ValueError(f"Frozen plan changed for {name}")
        runs[manifest["model_key"]] = (manifest, groups)
    if len(runs) != 2:
        raise ValueError("The frozen flagship experiment requires two repair models")
    (_, first), (_, second) = runs.values()
    if first.keys() != second.keys():
        raise ValueError("The repair runs must contain the same eligible questions and languages")
    values = defaultdict(list)
    config = next(iter(runs.values()))[0]["config"]
    for pair in first:
        _, lang = pair
        a, b = first[pair], second[pair]
        for label in ("prefix", "gold_repair", "placebo_repair"):
            if (a[label]["repair_id"] != b[label]["repair_id"] or
                    a[label]["shared_layout_id"] != b[label]["shared_layout_id"]):
                raise ValueError(f"Repair layout differs across models: {pair}")
        if a["prefix"]["available"] or b["prefix"]["available"] or not (
                a["gold_repair"]["available"] and b["gold_repair"]["available"]) or (
                a["placebo_repair"]["available"] or b["placebo_repair"]["available"]):
            raise ValueError(f"Repair availability check failed: {pair}")
        by_model = {key: pair_values(groups[pair]) for key, (_, groups) in runs.items()}
        cluster = a["prefix"]["cluster"]
        for key, effects in by_model.items():
            for contrast, value in effects.items():
                values[(key, lang, "all", contrast)].append((cluster, value))
                state = a["prefix"]["anchor_passage_state"]
                values[(key, lang, state, contrast)].append((cluster, value))
        first_key, second_key = runs.keys()
        for contrast in by_model[first_key].keys() & by_model[second_key].keys():
            values[(f"{first_key}_minus_{second_key}", lang, "all", contrast)].append(
                (cluster, by_model[first_key][contrast] - by_model[second_key][contrast]))
    rows = [{"model": key, "language": lang, "anchor_state": state, "contrast": contrast,
             **interval(group, config["bootstrap_draws"], config["seed"])}
            for (key, lang, state, contrast), group in sorted(values.items())]
    write_csv(out / "repair_contrasts.csv", rows)
    language_rows = []
    for key, (_, cases) in runs.items():
        for lang in config["languages"]:
            if lang == "eng_Latn":
                continue
            gaps = []
            for example_id, variant in cases:
                english = cases.get((example_id, "eng_Latn"))
                if variant != lang or english is None:
                    continue
                local = cases[(example_id, variant)]
                difference = pair_values(local)["gold_minus_placebo"] - pair_values(english)["gold_minus_placebo"]
                gaps.append((local["prefix"]["cluster"], difference))
            language_rows.append({"model": key, "language": lang, "reference": "eng_Latn",
                                  **interval(gaps, config["bootstrap_draws"], config["seed"])})
    write_csv(out / "repair_language_gaps.csv", language_rows)
    return {"contrasts": len(rows), "shared_pairs": len(first), "repair_budget": frozen["repair_budget"]}
