"""Example research script: polynomial ridge regression trained by gradient descent.

A standalone Hydra app showing the pattern for real projects: Hydra builds
the config, ``run_experiment`` tracks it in MLflow. Try:

    python train.py                                  # defaults from configs/config.yaml
    python train.py model.degree=8 optim.lr=0.05     # override anything
    python train.py -m model.degree=2,4,8 seed=0,1   # sweep (one MLflow run each)
    azar submit -- python train.py model.degree=8    # queue it for a worker
"""

from __future__ import annotations

import hydra
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from numpy.polynomial import legendre  # noqa: E402
from omegaconf import DictConfig  # noqa: E402

from azar_run_flow import Run, run_experiment  # noqa: E402


def truth(x: np.ndarray) -> np.ndarray:
    return np.sin(3 * np.pi * x) * np.exp(-x) + 0.5 * x


def make_split(n: int, noise: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    x = rng.uniform(-1, 1, n)
    return x, truth(x) + rng.normal(0, noise, n)


def experiment(run: Run, cfg: dict) -> dict:
    data_rng = np.random.default_rng(cfg["data"]["seed"])  # data fixed independently of the run seed
    (x_tr, y_tr), (x_val, y_val) = (make_split(cfg["data"][f"n_{s}"], cfg["data"]["noise"], data_rng)
                                    for s in ("train", "val"))
    degree, alpha, lr = cfg["model"]["degree"], cfg["model"]["alpha"], cfg["optim"]["lr"]
    X_tr, X_val = legendre.legvander(x_tr, degree), legendre.legvander(x_val, degree)

    w = np.random.normal(0, 0.01, degree + 1)  # uses the seed set by azar_run
    for step in range(cfg["optim"]["steps"]):
        grad = 2 * X_tr.T @ (X_tr @ w - y_tr) / len(y_tr) + 2 * alpha * np.r_[0, w[1:]]
        w -= lr * grad
        if step % 10 == 0 or step == cfg["optim"]["steps"] - 1:
            run.metrics({"train_mse": np.mean((X_tr @ w - y_tr) ** 2),
                         "val_mse": np.mean((X_val @ w - y_val) ** 2)}, step=step)

    final = {"final_val_mse": float(np.mean((X_val @ w - y_val) ** 2))}
    run.metrics(final)
    run.array("weights", w)

    grid = np.linspace(-1, 1, 400)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(x_tr, y_tr, s=10, label="train")
    ax.plot(grid, truth(grid), "k--", label="truth")
    ax.plot(grid, legendre.legvander(grid, degree) @ w, label=f"fit (degree {degree})")
    ax.legend()
    run.figure("fit.png", fig)
    plt.close(fig)
    return final


@hydra.main(config_path="configs", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    run_experiment(
        experiment,
        config=cfg,
        experiment_name=cfg.experiment_name,
        run_name=f"deg{cfg.model.degree}-a{cfg.model.alpha:g}-s{cfg.seed}",
    )


if __name__ == "__main__":
    main()
