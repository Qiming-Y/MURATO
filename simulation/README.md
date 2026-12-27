# Main simulation

This directory contains the five learning policies and the physical environment used for the main comparison. Run each snapshot in a separate Python process.

- Start with [train_job.py](train_job.py) for a configured run and [evaluate.py](evaluate.py) to load a saved policy.
- Inspect [UAVMECEnv.py](UAVMECEnv.py) for target assignment, [scheduler.py](scheduler.py) for workload allocation and [physical_env.py](physical_env.py) for channel, energy and deadline accounting.
- See [agents.py](agents.py) and [mappo_agent.py](mappo_agent.py) for policy updates.

The [project guide](../README.md) lists installation, test commands and the training protocol.
