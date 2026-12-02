"""Synthetic research experiment: polynomial ridge regression.

A standalone Hydra app, standing in for a real research repository. It only
depends on azar_run_flow for tracking and knows nothing about the research
loop that drives it.

    python run.py model.degree=8 model.alpha=1e-3
"""

from __future__ import annotations

import hydra
import numpy as np
from numpy.polynomial import legendre
from omegaconf import DictConfig

from azar_run_flow import run_experiment


def truth(x: np.ndarray) -> np.ndarray:
    return np.sin(3 * np.pi * x) * np.exp(-x) + 0.5 * x


def make_data(cfg: DictConfig) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(cfg.data.seed)
    out = {}
    for split in ("train", "val", "test"):
        n = cfg.data[f"n_{split}"]
        x = rng.uniform(-1, 1, n)
        out[split] = (x, truth(x) + rng.normal(0, cfg.data.noise, n))
    return out


def features(x: np.ndarray, degree: int) -> np.ndarray:
    return legendre.legvander(x, degree)


def fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    penalty = alpha * np.eye(X.shape[1])
    penalty[0, 0] = 0.0  # do not shrink the intercept
    return np.linalg.lstsq(X.T @ X + penalty, X.T @ y, rcond=None)[0]


def experiment(run, config: dict) -> dict:
    split = config["eval"]["split"]
    if split not in ("val", "test"):
        raise ValueError(f"unknown eval.split {split!r}")
    data = make_data(DictConfig(config))
    degree, alpha = int(config["model"]["degree"]), float(config["model"]["alpha"])

    Xtr, ytr = features(data["train"][0], degree), data["train"][1]
    w = fit_ridge(Xtr, ytr, alpha)
    Xev, yev = features(data[split][0], degree), data[split][1]

    metrics = {
        "train_mse": float(np.mean((Xtr @ w - ytr) ** 2)),
        f"{split}_mse": float(np.mean((Xev @ w - yev) ** 2)),
        "weight_norm": float(np.linalg.norm(w[1:])),
        "n_params": float(w.size),
    }
    run.metrics(metrics)
    return metrics


@hydra.main(config_path="configs", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    run_experiment(
        experiment,
        config=cfg,
        experiment_name=cfg.experiment_name,
        run_name=f"deg{cfg.model.degree}-a{cfg.model.alpha:g}-{cfg.eval.split}",
        log_system_metrics=False,
    )


if __name__ == "__main__":
    main()
