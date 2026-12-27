# Component and scale experiments

This snapshot extends the main simulator with fixed targets, local-only execution and variable fleet sizes. [train_job.py](train_job.py) accepts the switches below.

| Switch | Experiment |
| --- | --- |
| `--fixed-targets` | Keep the initial targets and UAV assignments throughout a mission. |
| `--disable-forwarding` | Process work locally while retaining the recipient action head. |
| `--n-agents` and `--n-users` | Train a policy at the given fleet size and user count. |

Use both switches together for the fourth component setting. The [extension tests](test_t08_extensions.py) check the switches and the training interface. See the [project guide](../README.md) for the shared settings.
