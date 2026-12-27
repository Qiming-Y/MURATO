"""Compare physical state and feedback under a common scripted action sequence."""
import json
import os
from pathlib import Path
import subprocess
import sys


def compare(snapshot):
    import numpy as np
    sys.path[:0] = [str(snapshot)]
    from env_factory import make_env
    config = json.loads((snapshot / "combined_poisson.json").read_text())
    scales = (0, 3, 6, 9)
    environments = [make_env(3, 50, 100, scale, 7202, "physical-v1", config) for scale in scales]
    initial = [env.reset() for env in environments]
    for obs in initial[1:]:
        np.testing.assert_array_equal(initial[0], obs)
    measures = ("arrived_work", "completed_work", "backlog_work", "global_completion_rate",
                "hp_completion", "avg_delay", "system_energy_j", "load_balance",
                "deadline_violation_fraction_matured", "throughput_units_per_second")
    reward_changed = [False] * 3
    for t in range(100):
        actions = [[(t // 10 + 4 * i) % 12, 0.6, (i + 1) % 3] for i in range(3)]
        obs, reward, done, info = environments[0].step(actions)
        for j, env in enumerate(environments[1:]):
            obs_j, reward_j, done_j, info_j = env.step(actions)
            np.testing.assert_array_equal(obs, obs_j)
            np.testing.assert_array_equal(environments[0].task_queue, env.task_queue)
            np.testing.assert_array_equal(environments[0].uav_states, env.uav_states)
            if done != done_j or any(info[k] != info_j[k] for k in measures):
                raise RuntimeError(f"Physical mismatch after slot {t+1}")
            reward_changed[j] |= not np.array_equal(reward, reward_j)
    if not all(reward_changed) or not done:
        raise RuntimeError("Expected changed rewards in all noisy runs and a completed horizon")
    print(snapshot.name, "passed, 4 scales x 100 slots, identical states and service metrics, different rewards")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    snapshots = ("simulation", "ablation")
    if len(sys.argv) == 1:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
        for version in snapshots:
            subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), version],
                           env=env, check=True)
    elif len(sys.argv) == 2 and sys.argv[1] in snapshots:
        compare(root / sys.argv[1])
    else:
        raise SystemExit("Run this file without any arguments")
