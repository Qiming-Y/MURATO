"""Replay one locally trained checkpoint on individually seeded layouts."""
import argparse
import json
from pathlib import Path
import os
import math
import shutil
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", choices=["simulation", "ablation"], default="simulation")
    parser.add_argument("--training", type=Path, required=True, help="One train_job.py output")
    parser.add_argument("--checkpoint", choices=["final", "1500", "3000", "4000", "5000"],
                        default="final")
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.start < 0 or args.count < 1 or args.output.exists():
        parser.error("Use nonnegative seeds, a positive count and a new output file")
    source = Path(__file__).resolve().parent / args.snapshot
    configs = list(args.training.glob("*/run_config.json"))
    if len(configs) != 1:
        parser.error("Expected exactly one run beneath the training directory")
    config = configs[0]
    meta = json.loads(config.read_text(encoding="utf-8"))
    if meta["policy"] not in ("maddpg", "m3ddpg", "rmaddpg", "rm3ddpg", "mappo"):
        parser.error("Unsupported policy")
    if (args.snapshot == "ablation") != ("FIXED_TARGETS" in meta["config"]):
        parser.error("Snapshot does not match the run configuration")
    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    sys.path.insert(0, str(source))
    import evaluate
    rows = []
    with tempfile.TemporaryDirectory() as directory:
        local = Path(directory)
        (local / "models").mkdir()
        shutil.copyfile(config, local / "run_config.json")
        suffix = "final" if args.checkpoint == "final" else "ep" + args.checkpoint
        for i in range(meta["config"]["N_AGENTS"]):
            path = config.parent / "models" / f"agent_{i}_{suffix}.pt"
            shutil.copyfile(path, local / "models" / f"agent_{i}_final.pt")
        for seed in range(args.start, args.start + args.count):
            metrics = evaluate.evaluate(local, episodes=1, env_seed=seed)["mean"]
            if abs(metrics["completed_work"] + metrics["backlog_work"] - metrics["arrived_work"]) > 1e-6:
                raise RuntimeError(f"Work imbalance on layout {seed}")
            if not all(math.isfinite(x) for x in metrics.values()):
                raise RuntimeError(f"Nonfinite metric on layout {seed}")
            rows.append({"env_seed": seed, "metrics": metrics})
    means = {k: sum(r["metrics"][k] for r in rows) / len(rows)
             for k in ("global_completion_rate", "system_energy_j")}
    record = {"snapshot": args.snapshot, "checkpoint": args.checkpoint, "policy": meta["policy"],
              "training_seed": meta["seed"], "noise_scale": meta["noise_std"],
              "evaluations": rows, "means": means}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(record, f, indent=2, allow_nan=False)
        f.write("\n")
    print(f"Evaluated {len(rows)} individually seeded layouts")


if __name__ == "__main__":
    main()
