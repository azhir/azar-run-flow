# Study report — synthetic-ridge

*Study* `synthetic-ridge-bfcee17` · *created* 2026-12-02T04:25:16+00:00 · *protocol sha256* `e00d019289d9654e` · *journal head* `07b83c07ddb0df91` (57 events)

## Question and pre-registered hypothesis

**Question.** Can a regularised polynomial model, selected on validation data only, recover a smooth nonlinear signal from 40 noisy samples substantially better than a linear fit?

**H1.** The Legendre-polynomial ridge configuration with the best validation MSE reduces held-out test MSE by at least 50% relative to ordinary least-squares linear regression.

Decision rule (fixed before any run): the configuration with the best validation `val_mse` is evaluated once on the held-out split (`eval.split=test`), together with baseline `linear-ols`. H1 is supported if `test_mse` improves by at least 50% relative to the baseline.

## Result

**H1 is SUPPORTED.** The selected configuration `{'model.alpha': 1e-05, 'model.degree': 10}` (i02-p1) reached test_mse = 0.1343 versus 0.8771 for baseline `linear-ols`, a relative improvement of 84.7% (threshold 50%).

| | validation `val_mse` | hold-out `test_mse` |
|---|---|---|
| selected (i02-p1) | 0.119 | 0.1343 |
| baseline `linear-ols` | 0.8881 | 0.8771 |
| relative improvement | 0.866 | 0.8469 |

The hold-out split was evaluated exactly once, after the search had stopped; no hold-out value was available to the agent at any point.

The search stopped because: **no_improvement**.

![search progress](progress.png)

*Each dot is one experiment run's validation `val_mse`; the orange step line is the best value found so far; dashed lines are the protocol baselines.*

## Experiments

| run | iter | overrides | status | val_mse | other metrics | MLflow run |
|---|---|---|---|---|---|---|
| baseline-cubic-ols | 0 | `{'model.alpha': 0.0, 'model.degree': 3}` | completed | 0.6917 | n_params=4, train_mse=0.7307, weight_norm=1.455 | `996a7b5553c6` |
| baseline-linear-ols | 0 | `{'model.alpha': 0.0, 'model.degree': 1}` | completed | 0.8881 | n_params=2, train_mse=0.8982, weight_norm=1.007 | `fc406132c427` |
| i01-p0 | 1 | `{'model.alpha': 0.01, 'model.degree': 5}` | completed | 0.7186 | n_params=6, train_mse=0.6288, weight_norm=1.759 | `148ad3925f0e` |
| i01-p1 | 1 | `{'model.alpha': 0.001, 'model.degree': 10}` | completed | 0.1191 | n_params=11, train_mse=0.07313, weight_norm=3.25 | `e99ecf4804b5` |
| i01-p2 | 1 | `{'model.alpha': 1e-07, 'model.degree': 18}` | completed | 0.945 | n_params=19, train_mse=0.05958, weight_norm=4.467 | `98fa31e15222` |
| i01-p3 | 1 | `{'model.alpha': 0.1, 'model.degree': 18}` | completed | 0.1387 | n_params=19, train_mse=0.06124, weight_norm=3.2 | `e34202e4da9b` |
| i02-p0 | 2 | `{'model.alpha': 0.001, 'model.degree': 8}` | completed | 0.3537 | n_params=9, train_mse=0.1815, weight_norm=2.866 | `4e728c34ef19` |
| i02-p1 | 2 | `{'model.alpha': 1e-05, 'model.degree': 10}` | completed | 0.119 | n_params=11, train_mse=0.07313, weight_norm=3.251 | `814ce09dc678` |
| i02-p2 | 2 | `{'model.alpha': 0.01, 'model.degree': 13}` | completed | 0.144 | n_params=14, train_mse=0.06161, weight_norm=3.325 | `b6eb0e1d9b42` |
| i02-p3 | 2 | `{'model.alpha': 1.0, 'model.degree': 18}` | completed | 0.1803 | n_params=19, train_mse=0.1071, weight_norm=2.527 | `018785e1a997` |
| i03-p0 | 3 | `{'model.alpha': 0.0001, 'model.degree': 9}` | completed | 0.1319 | n_params=10, train_mse=0.08157, weight_norm=3.204 | `d89b2dd6a6d2` |
| i03-p1 | 3 | `{'model.alpha': 0.1, 'model.degree': 10}` | completed | 0.122 | n_params=11, train_mse=0.07394, weight_norm=3.147 | `b0e9ab2b8f2c` |
| i03-p2 | 3 | `{'model.alpha': 0.001, 'model.degree': 12}` | completed | 0.138 | n_params=13, train_mse=0.0657, weight_norm=3.276 | `43c650f67dcf` |
| i03-p3 | 3 | `{'model.alpha': 0.03, 'model.degree': 15}` | completed | 0.1748 | n_params=16, train_mse=0.06071, weight_norm=3.355 | `1b0f9dc470f3` |
| final-baseline-linear-ols | 3 | `{'model.alpha': 0.0, 'model.degree': 1}` | completed | — | n_params=2, test_mse=0.8771, train_mse=0.8982, weight_norm=1.007 | `f3f34d997633` |
| final-selected | 3 | `{'model.alpha': 1e-05, 'model.degree': 10}` | completed | — | n_params=11, test_mse=0.1343, train_mse=0.07313, weight_norm=3.251 | `88ec47b42408` |

## Agent reasoning by iteration

### Iteration 1 — claude-code (inconclusive, continue)

Only the two baselines have run. baseline-linear-ols has val_mse=0.888 (train 0.898). baseline-cubic-ols has val_mse=0.692 (train 0.731), which is 22.1% lower than linear on validation. So adding nonlinearity helps, but cubic OLS is well short of the 50% target, which would need val_mse of about 0.444 or lower. Train and val MSE are close for both baselines, so neither is overfitting; they are underfitting, limited by bias or noise. We don't know the noise floor. If the noise variance is near 0.5 or higher, H1 may be impossible no matter how the model is tuned. Nothing in the search space (Legendre degree × ridge alpha) has been explored yet, so the evidence is inconclusive. Also, H1 is defined on held-out test MSE, and validation is only a proxy for it.

| proposal | overrides | validation | rationale |
|---|---|---|---|
| i01-p0 | `{'model.alpha': 0.01, 'model.degree': 5}` | ok | Moderate degree with light ridge. Tests whether a small step past cubic captures the remaining bias without risking variance. |
| i01-p1 | `{'model.alpha': 0.001, 'model.degree': 10}` | ok | Higher degree with small regularisation. Probes whether higher-frequency structure matters. |
| i01-p2 | `{'model.alpha': 1e-07, 'model.degree': 18}` | ok | Overfitting control: high degree with almost no ridge. Separates the effect of capacity from the effect of regularisation, since it will be compared with the next run at the same degree. |
| i01-p3 | `{'model.alpha': 0.1, 'model.degree': 18}` | ok | Same high degree with strong ridge. Paired with the near-unregularised degree-18 run, it isolates what ridge contributes at fixed capacity. |

### Iteration 2 — claude-code (supports, continue)

The search has found a large improvement on validation. i01-p1 (degree 10, alpha 1e-3) reaches val_mse=0.119, against 0.888 for baseline-linear-ols. That is an 86.6% relative reduction, well past the 50% threshold, which needs val_mse ≤ 0.444. The next best is i01-p3 (degree 18, alpha 0.1) at val_mse=0.139, a 84.4% reduction. So two quite different configurations clear the bar by a wide margin, and the result does not hinge on one lucky setting.

Three other patterns:
- **Low degree is not enough.** i01-p0 (degree 5, alpha 0.01) gets val_mse=0.719, barely better than cubic-ols at 0.692. The signal seems to need roughly degree 8 or higher, which explains why the baselines underfit.
- **High degree needs regularisation.** i01-p2 (degree 18, alpha 1e-7) has train_mse=0.060 but val_mse=0.945, which is classic overfitting and worse than linear. At the same degree, i01-p3 with alpha 0.1 gets val_mse=0.139.
- **The noise floor looks low.** Train MSE bottoms out around 0.06–0.07, so the worry I raised in iteration 1 (noise variance near 0.5 making H1 impossible) now looks unfounded.

Caveats:
- H1 is about held-out test MSE, and all of this is validation evidence.
- Picking the best of several configurations on a small validation set biases its score optimistically.
- With 40 samples, validation MSE is noisy.

The 86% margin makes it unlikely that this selection bias alone would push the test improvement below 50%, but that is not proven yet. For now the evidence supports H1 on validation only.

| proposal | overrides | validation | rationale |
|---|---|---|---|
| i02-p0 | `{'model.alpha': 0.001, 'model.degree': 8}` | ok | Locate the degree threshold between degree 5 (val 0.719) and degree 10 (val 0.119) at the alpha that is currently best. This tells us whether the gain comes from a sharp capacity jump or a gradual one. |
| i02-p1 | `{'model.alpha': 1e-05, 'model.degree': 10}` | ok | Test sensitivity to alpha at the best degree. This tells us whether degree 10 needs ridge at all, or whether near-OLS also generalises. |
| i02-p2 | `{'model.alpha': 0.01, 'model.degree': 13}` | ok | Probe the region between the two good configurations (degree 10 / alpha 1e-3 and degree 18 / alpha 0.1). This checks whether the good region is a broad ridge, where higher degree trades off against higher alpha. |
| i02-p3 | `{'model.alpha': 1.0, 'model.degree': 18}` | ok | Bracket alpha at high degree from above (1e-7 gave 0.945 and 0.1 gave 0.139). This checks whether stronger shrinkage improves things further or starts to underfit. |

### Iteration 3 — claude-code (supports, continue)

On validation data, the evidence supports H1. Iteration 2 did not meaningfully improve on the best result.

**Best result.** i02-p1 (degree 10, alpha 1e-5) has val_mse=0.119047. i01-p1 (degree 10, alpha 1e-3) had 0.119069. The difference is 0.02%, far below the 1% minimum relative improvement, so it is noise. Training error barely changed either (0.0731282 vs 0.0731283), so at degree 10 alpha has almost no effect anywhere between 1e-5 and 1e-3. Choosing between these two runs is essentially arbitrary. Against baseline-linear-ols (val_mse=0.888), either one is an 86.6% reduction, well past the 50% threshold of val_mse ≤ 0.444.

**What iteration 2 adds:**
- **Degree 10 seems to be roughly where the model has enough capacity.** i02-p0 (degree 8, alpha 1e-3) has val_mse=0.354 and train_mse=0.181. That is still a 60% reduction against linear, but about three times worse than degree 10, and the error comes from underfitting. With degree 5 at 0.719, the signal seems to need degree 9–10 or higher. Degree 9 hasn't been tested.
- **More degree doesn't help.** i02-p2 (degree 13, alpha 0.01) gets 0.144. i01-p3 (degree 18, alpha 0.1) gets 0.139. i02-p3 (degree 18, alpha 1.0) gets 0.180, with train_mse rising to 0.107, which looks like too much shrinkage. Configurations from degree 10 to 18, given suitable alpha, all land at about 0.12–0.18. So H1 holds on validation across many configurations, not just one.

**Caveats.**
- Everything above is validation evidence. H1 is about test MSE.
- The best validation score is biased optimistically because it was selected from 8 search configurations scored on a small validation split.
- There is a large margin: test MSE would have to come in about 3.7 times above the best validation score for the improvement to drop below 50%. That makes it unlikely that H1 will fail on test, but it doesn't prove it.

**This iteration.** The four new runs are meant to explain the results rather than optimise further:
- whether degree 9 is enough;
- whether degree 10–12 benefits from real regularisation;
- whether a regularised mid-high degree can beat degree 10.

Another improvement smaller than 1% would trigger the patience rule.

| proposal | overrides | validation | rationale |
|---|---|---|---|
| i03-p0 | `{'model.alpha': 0.0001, 'model.degree': 9}` | ok | Pins down the underfitting transition between degree 8 (val 0.354) and degree 10 (val 0.119). This tests whether degree 10 is the smallest model with enough capacity. |
| i03-p1 | `{'model.alpha': 0.1, 'model.degree': 10}` | ok | At degree 10, alpha 1e-5 and 1e-3 give the same result. This tests whether meaningful shrinkage reduces variance, or whether it starts adding bias as it did at degree 18 with alpha 1.0. |
| i03-p2 | `{'model.alpha': 0.001, 'model.degree': 12}` | ok | Fills the gap between degree 10 (0.119) and degree 13 (0.144, alpha 0.01). This checks whether extra capacity with light regularisation helps or starts overfitting. |
| i03-p3 | `{'model.alpha': 0.03, 'model.degree': 15}` | ok | Probes the regularised high-degree region between the alphas that worked at degree 13 and degree 18 (0.01 and 0.1). This tests whether a smooth high-degree fit can beat the degree-10 optimum. |

## Safeguards

- **Hold-out isolation:** every non-final run was forced to `eval.split=val` and checked against what MLflow recorded; NO leakage detected.
- **Protocol integrity:** pinned protocol sha256 `e00d019289d9654ee112b52a9e5ce2f1a42f40eb24f8a2d438b251b40e14dcd5`; 0 approved change(s).
- **Proposals not run:** 0 (0 outside the protocol, which would need human approval; 0 rejected as unsafe, malformed or duplicate).

## Compute budget

| resource | used | limit |
|---|---|---|
| iterations (agent decisions; 3 with experiments) | 3 | 5 |
| runs (incl. baselines and final) | 16 | 24 |
| run wall-clock seconds | 36.0 | 7200 |
| GPU-seconds | 36.0 | 7200 |
| agent cost (USD, as reported by Claude Code) | 0.20 | 5 |

## Reproducibility

- Research code: `/home/azhir/Documents/azar-run-flow/examples/synthetic_research` at commit `bfcee177b4c783299d55ed051e6e59aecf48286a`.
- Framework commit: `bfcee177b4c783299d55ed051e6e59aecf48286a`.
- Every run's resolved config, git state, packages and seed are logged in MLflow (`config/resolved.yaml`, `provenance/`).
- The journal is hash-chained; verify it with `azar-research verify <study>`.
- Re-running a command below repeats the confirmatory evaluation exactly as executed.

Confirmatory runs, exactly as executed:

```bash
# final-selected
cd /home/azhir/Documents/azar-run-flow/examples/synthetic_research && MLFLOW_TRACKING_URI=<tracking-uri> /home/azhir/Documents/azar-run-flow/.venv/bin/python run.py eval.split=test model.alpha=1e-05 model.degree=10
# final-baseline-linear-ols
cd /home/azhir/Documents/azar-run-flow/examples/synthetic_research && MLFLOW_TRACKING_URI=<tracking-uri> /home/azhir/Documents/azar-run-flow/.venv/bin/python run.py eval.split=test model.alpha=0.0 model.degree=1
```
