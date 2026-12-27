"""Short CPU train, save, fresh-process reload and evaluation of HA-RM3DDPG."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
CPU = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
           OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
           PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", MPLBACKEND="Agg")


def execute(root, command, log):
    with log.open("x", encoding="utf-8") as stream:
        result = subprocess.run([sys.executable, "-B", *map(str, command)], cwd=root,
                                env=CPU, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        print(log.read_text(encoding="utf-8", errors="replace")[-2500:], file=sys.stderr)
        raise RuntimeError(f"Exit {result.returncode}. See {log.name}")


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New results directory")
    args = parser.parse_args()
    out = args.output.resolve()
    root = HERE / "simulation"
    require(not out.is_relative_to(root), "Choose an output outside the source snapshot")
    out.mkdir(parents=True, exist_ok=False)
    CPU["MPLCONFIGDIR"] = str(out / "mpl")
    execute(root, ["train_job.py", "--policy", "rm3ddpg", "--device", "cpu",
                   "--threads", 1, "--episodes", 6, "--steps", 100, "--seed", 7101,
                   "--env-seed", 7201, "--noise-std", 3, "--diagnostics",
                   "--physical-config", "combined_poisson.json",
                   "--training-config", "lr_0.json",
                   "--output", out / "training"], out / "train.log")
    diag = json.loads((out / "training/pilot_diagnostics.json").read_text())
    require(diag["status"] == "completed" and diag["episodes"] == 6 and diag["steps"] == 600,
            "Training did not finish the expected 600 steps")
    require(diag["metrics_finite"] and not diag["resource_violations"],
            "Training metrics or resource accounting failed")
    agents = diag["agents"]
    require(len(agents) == 3 and all(a["all_parameters_finite"]
            and any(a["weights_changed"].values())
            and a["actual_training_projection"]["calls"] > 0 for a in agents),
            "Expected each UAV to update its policy and execute the projected step")
    runs = list((out / "training").glob("*/run_config.json"))
    require(len(runs) == 1, "Expected exactly one training run")
    run = runs[0].parent
    require(len(list((run / "models").glob("agent_*_final.pt"))) == 3,
            "Expected exactly three final checkpoints")
    execute(root, ["evaluate.py", run, "--episodes", 1, "--env-seed", 7202,
                   "--output", out / "evaluation.json"], out / "evaluate.log")
    row, = json.loads((out / "evaluation.json").read_text())["episodes"]
    require(row["steps"] == 100 and 0 <= row["global_completion_rate"] <= 1
            and row["system_energy_j"] > 0 and all(math.isfinite(v) for v in row.values()),
            "Invalid evaluation metrics")
    require(math.isclose(row["completed_work"] + row["backlog_work"], row["arrived_work"],
                         abs_tol=1e-6, rel_tol=1e-10), "Work conservation failed")
    summary = {"status": "passed", "purpose": "development smoke test only",
               "learner": "HA-RM3DDPG", "training_episodes": 6, "training_steps": diag["steps"],
               "policies_updated_and_reloaded": 3, "evaluation_seed": 7202,
               "evaluation_steps": row["steps"], "work_conservation": True,
               "resource_violations": 0}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
