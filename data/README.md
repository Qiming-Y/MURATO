# Recorded measurements

Each archive corresponds to a specific question. Run the verification commands from the [repository root](../README.md) to recompute results in a temporary directory.

| Study | Question |
| --- | --- |
| Main comparison | How do the five learners perform across common evaluation layouts? |
| Physical conditions and components | What changes across arrival and radio models, fixed targets and forwarding switches? |
| Matched controls | How do learned policies compare with deterministic steering rules on the same tasks? |
| Factorial | How do the reward proxy and projected action updates contribute under matched initialization? |
| Bandwidth | How does the availability of relay service change with the uplink budget? |
| Radio | What changes when the same trained policy encounters shadowing or link outages? |

Training seeds provide independent repeats for learned models. The deterministic rules use paired layouts. Some studies share reference runs. The study counts should therefore be read separately.
