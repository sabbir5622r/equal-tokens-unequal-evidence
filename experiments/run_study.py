import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from evidence_budget.common import read_json


ROOT = Path(__file__).resolve().parents[1]
STAGES = ("qwen-sweep", "qwen-repair", "gemma-repair", "qwen7b-repair", "gemma12b-repair",
          "position", "natural-qa")
REPLICATIONS = {"qwen7b-repair": "qwen7b", "gemma12b-repair": "gemma12b"}
SUPPORTING = {
    "position": ("position_experiment", "qwen7b-position-control"),
    "natural-qa": ("natural_replication", "qwen7b-natural-qa"),
}


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--max-minutes", type=int, default=510)
    parser.add_argument("--probe-only", action="store_true")
    return parser.parse_args()


def run_module(module, *args):
    subprocess.run([sys.executable, "-m", module, *map(str, args)], cwd=ROOT, check=True)


def evidence(*args):
    run_module("evidence_budget", *args)


def prepare_run(stage, base, runs, data_root):
    if stage in REPLICATIONS:
        run = runs / stage
        if not (run / "plan_manifest.json").is_file():
            evidence("--data-root", data_root, "replication-plan", "--model", REPLICATIONS[stage],
                     "--base", base, "--out", run)
        return run
    if stage in SUPPORTING:
        script, name = SUPPORTING[stage]
        run = runs / name
        if not (run / "plan_manifest.json").is_file():
            args = ["plan", "--run", run, "--config", ROOT / "config.yaml", "--data-root", data_root]
            if stage == "position":
                args.extend(["--base", base])
            run_module(f"experiments.{script}", *args)
        shutil.copy2(ROOT / "experiments" / f"{script}.py", run / f"{script}.py")
        return run
    run = base / stage
    if not (run / "plan_manifest.json").is_file():
        raise FileNotFoundError(f"Run flagship-plan before evaluating {stage}: {run}")
    return run


def main():
    args = parse_arguments()
    runs, results, data_root = (p.resolve() for p in (args.runs, args.results, args.data_root))
    base = runs / "flagship-qwen"
    run = prepare_run(args.stage, base, runs, data_root)
    gpu = ("--device", "cuda:0", "--attention", "sdpa", "--attention-block-size", "512")
    if args.stage in SUPPORTING:
        script = SUPPORTING[args.stage][0]
        run_module(f"experiments.{script}", "smoke", "--run", run)
    else:
        evidence("probe", "--run", run, *gpu)
    if args.probe_only:
        return

    if args.stage == "qwen-sweep":
        archive, root = "flagship-qwen-sweep-results.zip", base
    elif args.stage in {"qwen-repair", "gemma-repair"}:
        archive, root = "flagship-gemma-repair-rerun.zip", base
    else:
        archive = f"qwen7b-{args.stage}-checkpoint.zip" if args.stage in SUPPORTING else f"{run.name}-checkpoint.zip"
        root = run
    try:
        evidence("evaluate", "--run", run, *gpu, "--progress-every", "50", "--max-minutes", args.max_minutes)
    finally:
        evidence("checkpoint", "--run", root, "--out", results / archive)
    execution = read_json(run / "execution-001-000.json")
    if execution["complete"] != execution["expected"]:
        print(f"Saved partial results: {execution['complete']}/{execution['expected']}")
        return
    print(f"Completed {args.stage}. Archived in {results / archive}")


if __name__ == "__main__":
    main()
