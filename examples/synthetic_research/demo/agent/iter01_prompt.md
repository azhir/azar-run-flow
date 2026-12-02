# Study: synthetic-ridge — iteration 1

**Question.** Can a regularised polynomial model, selected on validation data only, recover a smooth nonlinear signal from 40 noisy samples substantially better than a linear fit?
**Hypothesis H1.** The Legendre-polynomial ridge configuration with the best validation MSE reduces held-out test MSE by at least 50% relative to ordinary least-squares linear regression.
Primary metric: `val_mse` (minimize). Success requires ≥50% relative improvement over baseline `linear-ols` on the hold-out set, which is evaluated once, after the search, on the configuration with the best validation score.

## Search space (autonomous changes allowed only here)
- `model.degree`: int in [1.0, 20.0]
- `model.alpha`: float in [1e-08, 100.0], log-scale

## Baselines
- `linear-ols`: {'model.degree': 1, 'model.alpha': 0.0}
- `cubic-ols`: {'model.degree': 3, 'model.alpha': 0.0}

## Results so far (validation split)
| run | iter | phase | overrides | status | metrics |
|---|---|---|---|---|---|
| baseline-cubic-ols | 0 | baseline | {'model.alpha': 0.0, 'model.degree': 3} | completed | n_params=4, runtime_seconds=0.0105969, train_mse=0.730736, val_mse=0.69174, weight_norm=1.4549 |
| baseline-linear-ols | 0 | baseline | {'model.alpha': 0.0, 'model.degree': 1} | completed | n_params=2, runtime_seconds=0.0106174, train_mse=0.898194, val_mse=0.888103, weight_norm=1.00728 |

Best so far: {'proposal_id': 'baseline-cubic-ols', 'overrides': {'model.alpha': 0.0, 'model.degree': 3}, 'metrics': {'n_params': 4.0, 'runtime_seconds': 0.010596944994176738, 'train_mse': 0.7307360238474627, 'val_mse': 0.6917401634394246, 'weight_norm': 1.4548950682058028}}

## Budget
- iterations: 0/5
- runs: 2/24 (final evaluation reserves 2)
- runs you may propose now: at most 4
- stopping rules: {'target': None, 'patience': 2, 'min_relative_delta': 0.01, 'min_iterations': 3}

Interpret the evidence, then decide: continue with new proposals, or stop.
The protocol requires at least 3 iterations: this iteration must propose experiments.