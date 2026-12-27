# MURATO

**Joint trajectory planning and task offloading for multi-UAV edge computing**

MURATO steers UAVs toward outstanding work. A coordinator updates demand-weighted targets, each policy chooses a heading, speed and offloading recipient, and a shared scheduler allocates local and relayed work. The simulator tracks radio time, processor capacity, energy and deadlines over 100 one-second slots.

[Simulator](simulation/) · [Component experiments](ablation/) · [Measurements](data/) · [Verification](verify.py)

## What the experiments show

| Question | Comparison | Mean change in completed work as a share of demand |
| --- | --- | --- |
| Does refreshing targets help? | Dynamic versus fixed targets with forwarding enabled, initial task pool, zero reward noise | **+8.12 percentage points** across five paired seeds, all positive |
| Does the option to forward during training affect the learned policy? | Forwarding enabled versus disabled in training, with local execution at test time | **+10.65 points** at noise scale 0 and **+8.82 points** at scale 9 |
| Which update contributes most under matched initialization? | Reward proxy averaged over both settings of the action update, Poisson arrivals, noise scale 3 | **+12.79 points**, positive in all five pairs |

The matched study compares four update combinations. Enabling both updates increased mean completion by 10.07 points and reduced the deadline violation rate among matured work by 5.60 points. Mean delay for served work rose by 1.70 s. Completion improved in three of five pairs, with a descriptive 95% interval of −0.04 to +19.78 points for the mean difference.

## Recompute the results

Use Python 3.12 with NumPy for offline verification. The commands below start from a fresh checkout and use no model weights.

```sh
git clone https://github.com/Qiming-Y/MURATO.git
cd MURATO
python -m pip install numpy==2.1.0
python -B verify.py
```

The verifier checks the source inventory and archive digests, extracts each study to a temporary directory and recalculates the statistics. A successful run ends with **PASS All requested checks completed.**

| Command | Inputs checked |
| --- | --- |
| `python -B verify.py --study results` | 8,000 validation records, 100 training curves and 10,550 evaluations across four panels |
| `python -B verify.py --study components` | 6,250 physical-condition evaluations, 1,500 component runs and 500 shared reference evaluations |
| `python -B verify.py --study controls` | 100 rule evaluations and 550 shared reference evaluations |
| `python -B verify.py --study factorial` | 20 trained models in five matched blocks and 1,000 evaluations |
| `python -B verify.py --study bandwidth` | 1,200 missions with fixed or scaled uplink capacity |
| `python -B verify.py --study radio` | 5,000 evaluations with fixed policies under four channel settings |

Add `--details` to inspect the underlying comparisons. For machine-readable matched-update results run `python -B check_studies.py --study factorial --json`. Study counts include shared references.

## Train and reload a policy

Install the [simulation dependencies](requirements.txt) in a fresh Python 3.12 environment. Run these commands from the repository root. Choose a new output directory each time.

```sh
python -m pip install -r requirements.txt
python -B demo.py --output example
python -B replay.py --training example/training --start 7202 --count 2 --output replay.json
```

The example trains three HA-RM3DDPG policies for six episodes on CPU, checks parameter updates and resource accounting, then loads the saved policies in a separate process. Inspect `example/summary.json` for `"status": "passed"`. The first replay layout reproduces the example evaluation. The short run tests the training pipeline.

### Full training settings

The main comparison uses 3 UAVs, 50 users and 5,000 episodes per model. This command runs one training configuration.

```sh
python -B simulation/train_job.py --policy rm3ddpg --device cpu --threads 1 --episodes 5000 --steps 100 --seed 101 --env-seed 1101 --noise-std 3 --physical-config simulation/initial_clean.json --training-config simulation/lr_0.json --output main_run
```

| Learner | Policy argument | Learning rates in each directory |
| --- | --- | --- |
| MADDPG | `maddpg` | `lr_0.json` |
| M3DDPG | `m3ddpg` | `lr_2.json` |
| RMADDPG | `rmaddpg` | `lr_1.json` |
| HA-RM3DDPG | `rm3ddpg` | `lr_0.json` |
| MAPPO | `mappo` | `lr_4.json` |

Pair training seeds 101, 202, 303, 404 and 505 with environment seeds 1101, 1202, 1303, 1404 and 1505. Use reward noise scales 0, 3, 6 and 9. Score checkpoints 1500, 3000, 4000 and 5000 on layouts 8300–8319, writing each output separately.

```sh
python -B replay.py --training main_run --checkpoint 1500 --start 8300 --count 20 --output validation_1500.json
```

Select the highest mean completion, breaking ties by lower mean system energy and then the earlier checkpoint. Evaluate the selected checkpoint on 50 layouts starting at 2026121801. For component runs use [ablation/train_job.py](ablation/train_job.py) with the switches documented [here](ablation/), then use `--snapshot ablation` in the replay command. Physical and component studies use the final checkpoint.

### Run the implementation tests

```sh
python -B simulation/test_t04.py
python -B simulation/test_t08.py
python -B ablation/test_t08_extensions.py
python -B check_feedback.py
```

## Reading the data

Each learned model contributes its mean over layouts. Paired estimates use five training seeds. The rules use paired layouts conditional on the trained models. The five-learner panel was chosen after earlier results were inspected, excluding a stronger historical comparator. The validation layouts were also used to choose learning rates. The new test layouts assess generalization within that panel.

[Source provenance](provenance.json) maps the main and component modules to snapshots `b18aeaf` and `454a1d6`. The public layout groups each snapshot in one directory and removes an unused initializer. The recorded studies retain their original file fingerprints. Historical weights and some study-specific training drivers remain outside the repository. The verification commands recompute the reported measurements, while the training commands generate new models.
