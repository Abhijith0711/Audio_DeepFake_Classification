"""Stage 1 screen: M1, the no-coherence control, and the fixed M3, on development data only.

The control is clean plus degraded cross-entropy (M2 with gamma_pc=0). It differs from
M3 only in the coherence terms, so M3 minus control is the effect of coherence.
One seed is a screen, not a result to report. The evaluation split is never scored.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.datasets.atadd_manifest_dataset import find_project_root

CONFIG = "configs/proposed/e7_ft_rcl_stage1.yaml"

RUNS = {
    "m1": ("M1", ()),
    "control": ("M2", ("ft_rcl.gamma_pc=0.0",)),
    "m3": ("M3", ()),
}
# Coherence-strength sweep for M3, tuned on development data.
SWEEP = {
    "m3_gamma_x3": ("M3", ("ft_rcl.gamma_pc=3.0", "ft_rcl.gamma_ftsc=1.5")),
    "m3_gamma_x10": ("M3", ("ft_rcl.gamma_pc=10.0", "ft_rcl.gamma_ftsc=5.0")),
    "m3_beta_0.5": ("M3", ("ft_rcl.beta=0.5",)),
}


def experiment_id(name, seed):
    return f"E7_stage1_{name}_s{seed}"


def build_command(name, seed, extra=()):
    mode, overrides = {**RUNS, **SWEEP}[name]
    command = [
        sys.executable, "-m", "src.training.train",
        "--config", CONFIG,
        "--mode", mode,
        "--seed", str(seed),
        "--experiment-id", experiment_id(name, seed),
        "--eval-splits", "dev",
    ]
    for item in (*overrides, *extra):
        command.extend(["--set", item])
    return command


def summarize(root, names, seed):
    """Development scores at each run's selected epoch."""
    rows = []
    for name in names:
        directory = root / "experiments" / experiment_id(name, seed)
        summary_path = directory / "run_summary.json"
        if not summary_path.exists():
            continue
        best = json.loads(summary_path.read_text())["best_epoch"]
        history = pd.read_csv(directory / "training_history.csv")
        row = history[history["epoch"] == best].iloc[0]
        rows.append({
            "run": name,
            "best_epoch": best,
            "selection_score": row["selection_score"],
            "clean_auroc": 2 * row["selection_score"] - row["dev_degraded_score"],
            "degraded_auroc": row["dev_degraded_score"],
            "full_dev_type_avg_auroc": row["dev_type_avg_auroc"],
            "coherence_share": row.get("train_coherence", float("nan")) / row["train_loss"],
        })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--runs", nargs="+", default=list(RUNS), choices=[*RUNS, *SWEEP])
    parser.add_argument("--set", dest="extra", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    root = find_project_root()

    if not args.summarize_only:
        for name in args.runs:
            command = build_command(name, args.seed, args.extra)
            print(" ".join(command))
            if not args.dry_run:
                subprocess.run(command, cwd=root, check=True)

    if args.dry_run:
        return

    table = summarize(root, [*RUNS, *SWEEP], args.seed)
    output = root / "results" / "tables" / f"stage1_screen_dev_s{args.seed}.csv"
    table.to_csv(output, index=False)
    print(table.round(4).to_string(index=False))
    print(output)


if __name__ == "__main__":
    main()
