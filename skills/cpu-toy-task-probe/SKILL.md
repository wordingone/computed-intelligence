---
name: cpu-toy-task-probe
description: Run fast deterministic CPU synthetic ground-truth tasks (causal shift, associative recall, sparse MoE routing) in seconds before approving GPU training runs or architecture changes.
---

# CPU Toy-Task Probe

Before launching multi-hour GPU training or declaring a model architecture non-learning, prove the training loop learns a known-truth synthetic task on CPU in under two seconds.

## Built-In Probes

Run all three reference probes from the CLI:

```bash
ci-verify toy-task --task all --seed 0 --format markdown
```

Or run an individual task:

- `ci-verify toy-task --task causal_shift` — verifies sequence token prediction $y_t = (x_t + 1) \bmod V$ beats chance $1/V$ to >= 90% accuracy with clear loss drop.
- `ci-verify toy-task --task associative_recall` — verifies attention/context lookup retrieves exact key-value pairs to >= 85% accuracy.
- `ci-verify toy-task --task sparse_moe` — verifies sparse routing both achieves >= 85% classification accuracy and keeps active expert utilization above collapse threshold.

## Plugging In Your Own Training Step

Pass a custom `trainer_factory` directly into the Python API:

```python
from computed_intelligence.verifiers.toy_task import run_causal_shift_toy

report = run_causal_shift_toy(my_trainer_factory, vocab_size=16, steps=80, seed=0)
assert report.passed, report.to_markdown()
```

## Failure Interpretation

- `TOY_TASK_FAILED_TO_LEARN` / `TOY_RECALL_FAILED`: stop immediately and run `grad_flow` + `causal_eval` before spending GPU hours.
- `MOE_ROUTER_COLLAPSE`: router is collapsing tokens onto too few experts; inspect auxiliary load-balance loss, router gradient norms, and expert dispatch masks.
- `TOY_NON_FINITE_LOSS`: learning rate, normalization, or mixed-precision scaling diverged at toy scale.
