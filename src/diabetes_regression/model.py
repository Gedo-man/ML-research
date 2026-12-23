"""y ~ Normal(alpha + x beta, sigma), on standardized data."""

from __future__ import annotations

import arviz as az
import numpy as np
import pymc as pm


def build_model(x: np.ndarray, y: np.ndarray) -> pm.Model:
    """Wide priors: a one-unit step here is one standard deviation of the data."""
    if x.ndim != 2 or y.shape != (x.shape[0],):
        raise ValueError(f"expected x (n, p) and y (n,), got {x.shape} and {y.shape}")
    with pm.Model() as model:
        alpha = pm.Normal("alpha", mu=0.0, sigma=5.0)
        beta = pm.Normal("beta", mu=0.0, sigma=2.5, shape=x.shape[1])
        sigma = pm.HalfNormal("sigma", sigma=1.0)
        pm.Normal("y_obs", mu=alpha + pm.math.dot(x, beta), sigma=sigma, observed=y)
    return model


def sample(x: np.ndarray, y: np.ndarray, *, draws: int, tune: int, chains: int, target_accept: float, seed: int) -> az.InferenceData:
    with build_model(x, y):
        return pm.sample(draws=draws, tune=tune, chains=chains, target_accept=target_accept, random_seed=seed, progressbar=False)


def predict(idata: az.InferenceData, x: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One predicted score per posterior draw and patient, with the mean and sigma behind it."""
    post = idata.posterior.stack(draw_id=("chain", "draw"))
    beta = post["beta"].transpose("draw_id", ...).values
    mu = post["alpha"].values[:, None] + beta @ x.T
    sigma = post["sigma"].values[:, None]
    return rng.normal(mu, sigma), mu, sigma
