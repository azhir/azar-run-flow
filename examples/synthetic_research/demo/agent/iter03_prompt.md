# Study: synthetic-ridge — iteration 3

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
| i01-p0 | 1 | search | {'model.alpha': 0.01, 'model.degree': 5} | completed | n_params=6, runtime_seconds=0.0108368, train_mse=0.628809, val_mse=0.718554, weight_norm=1.75892 |
| i01-p1 | 1 | search | {'model.alpha': 0.001, 'model.degree': 10} | completed | n_params=11, runtime_seconds=0.0105949, train_mse=0.0731283, val_mse=0.119069, weight_norm=3.24978 |
| i01-p2 | 1 | search | {'model.alpha': 1e-07, 'model.degree': 18} | completed | n_params=19, runtime_seconds=0.0107163, train_mse=0.0595847, val_mse=0.94503, weight_norm=4.46718 |
| i01-p3 | 1 | search | {'model.alpha': 0.1, 'model.degree': 18} | completed | n_params=19, runtime_seconds=0.0109141, train_mse=0.0612358, val_mse=0.138673, weight_norm=3.20001 |
| i02-p0 | 2 | search | {'model.alpha': 0.001, 'model.degree': 8} | completed | n_params=9, runtime_seconds=0.0106414, train_mse=0.181469, val_mse=0.353703, weight_norm=2.86649 |
| i02-p1 | 2 | search | {'model.alpha': 1e-05, 'model.degree': 10} | completed | n_params=11, runtime_seconds=0.0521921, train_mse=0.0731282, val_mse=0.119047, weight_norm=3.25087 |
| i02-p2 | 2 | search | {'model.alpha': 0.01, 'model.degree': 13} | completed | n_params=14, runtime_seconds=0.010758, train_mse=0.0616119, val_mse=0.144001, weight_norm=3.32466 |
| i02-p3 | 2 | search | {'model.alpha': 1.0, 'model.degree': 18} | completed | n_params=19, runtime_seconds=0.0108637, train_mse=0.10707, val_mse=0.180339, weight_norm=2.52673 |

Best so far: {'proposal_id': 'i02-p1', 'overrides': {'model.alpha': 1e-05, 'model.degree': 10}, 'metrics': {'n_params': 11.0, 'runtime_seconds': 0.052192128998285625, 'train_mse': 0.07312818898113027, 'val_mse': 0.11904684879002649, 'weight_norm': 3.250869173364172}}

## Your previous interpretations
- iteration 1: Only the two baselines have run. baseline-linear-ols has val_mse=0.888 (train 0.898). baseline-cubic-ols has val_mse=0.692 (train 0.731), which is 22.1% lower than linear on validation. So adding nonlinearity helps, but cubic OLS is well short of the 50% target, which would need val_mse of about 0.444 or lower. Train and val MSE are close for both baselines, so neither is overfitting; they are underfitting, limited by bias or noise. We don't know the noise floor. If the noise variance is near 0.5 or higher, H1 may be impossible no matter how the model is tuned. Nothing in the search space (Legendre degree × ridge alpha) has been explored yet, so the evidence is inconclusive. Also, H1 is defined on held-out test MSE, and validation is only a proxy for it.
- iteration 2: The search has found a large improvement on validation. i01-p1 (degree 10, alpha 1e-3) reaches val_mse=0.119, against 0.888 for baseline-linear-ols. That is an 86.6% relative reduction, well past the 50% threshold, which needs val_mse ≤ 0.444. The next best is i01-p3 (degree 18, alpha 0.1) at val_mse=0.139, a 84.4% reduction. So two quite different configurations clear the bar by a wide margin, and the result does not hinge on one lucky setting.

Three other patterns:
- **Low degree is not enough.** i01-p0 (degree 5, alpha 0.01) gets val_mse=0.719, barely better than cubic-ols at 0.692. The signal seems to need roughly degree 8 or higher, which explains why the baselines underfit.
- **High degree needs regularisation.** i01-p2 (degree 18, alpha 1e-7) has train_mse=0.060 but val_mse=0.945, which is classic overfitting and worse than linear. At the same degree, i01-p3 with alpha 0.1 gets val_mse=0.139.
- **The noise floor looks low.** Train MSE bottoms out around 0.06–0.07, so the worry I raised in iteration 1 (noise variance near 0.5 making H1 impossible) now looks unfounded.

Caveats:
- H1 is about held-out test MSE, and all of this is validation evidence.
- Picking the best of several configurations on a small validation set biases its score optimistically.
- With 40 samples, validation MSE is noisy.

The 86% margin makes it unlikely that this selection bias alone would push the test improvement below 50%, but that is not proven yet. For now the evidence supports H1 on validation only.

## Budget
- iterations: 2/5
- runs: 10/24 (final evaluation reserves 2)
- runs you may propose now: at most 4
- stopping rules: {'target': None, 'patience': 2, 'min_relative_delta': 0.01, 'min_iterations': 3}

Interpret the evidence, then decide: continue with new proposals, or stop.
The protocol requires at least 3 iterations: this iteration must propose experiments.