"""Checks on patients the model has not seen."""

from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.special import logsumexp


def interval(draws: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
    """The middle `level` share of the draws, for each patient."""
    tail = (1 - level) / 2
    return np.quantile(draws, tail, axis=0), np.quantile(draws, 1 - tail, axis=0)


def inside(y: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    return (y >= low) & (y <= high)


def log_density(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Log predictive density of each patient, averaged over the posterior draws."""
    return logsumexp(stats.norm.logpdf(y, mu, sigma), axis=0) - np.log(mu.shape[0])


def least_squares(x: np.ndarray, y: np.ndarray, x_new: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ordinary least squares with its textbook prediction interval."""
    a = np.column_stack([np.ones(len(x)), x])
    b = np.column_stack([np.ones(len(x_new)), x_new])
    coef, *_ = np.linalg.lstsq(a, y, rcond=None)
    dof = len(y) - a.shape[1]
    s2 = ((y - a @ coef) ** 2).sum() / dof
    spread = np.sqrt(s2 * (1 + np.einsum("ij,jk,ik->i", b, np.linalg.inv(a.T @ a), b)))
    half = stats.t.ppf((1 + level) / 2, dof) * spread
    centre = b @ coef
    return centre, centre - half, centre + half
