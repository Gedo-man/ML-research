from __future__ import annotations

import numpy as np
import pymc as pm

from diabetes_regression.data import Scaler, load_patients
from diabetes_regression.evaluate import inside, interval, least_squares, log_density
from diabetes_regression.model import build_model, predict, sample


def test_data_and_scaling_use_only_the_given_patients():
    x, y, names = load_patients()
    assert x.shape == (442, 10) and y.shape == (442,) and len(names) == 10
    scaler = Scaler.fit(x[:300], y[:300])
    scaled = scaler.scale_x(x[:300])
    assert np.allclose(scaled.mean(0), 0) and np.allclose(scaled.std(0), 1)
    assert not np.allclose(scaler.scale_x(x[300:]).mean(0), 0)
    assert np.allclose(scaler.score(scaler.scale_y(y)), y)


def test_model_has_the_expected_variables():
    model = build_model(np.zeros((5, 3)), np.zeros(5))
    assert isinstance(model, pm.Model)
    assert {v.name for v in model.free_RVs} == {"alpha", "beta", "sigma"}


def test_ranges_and_density():
    draws = np.random.default_rng(0).normal(size=(20000, 1))
    low, high = interval(draws, 0.9)
    assert abs(low[0] + 1.645) < 0.05 and abs(high[0] - 1.645) < 0.05
    assert inside(np.array([0.0, 9.0]), low, high).tolist() == [True, False]
    density = log_density(np.array([0.0]), np.zeros((3, 1)), np.ones((3, 1)))
    assert np.allclose(density, -0.5 * np.log(2 * np.pi))


def test_sampler_finds_known_effects():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(200, 2))
    y = x @ np.array([0.8, -0.5]) + rng.normal(scale=0.3, size=200)
    idata = sample(x, y, draws=200, tune=300, chains=2, target_accept=0.9, seed=1)
    draws, mu, _ = predict(idata, x, rng)
    assert draws.shape == (400, 200)
    assert np.allclose(idata.posterior["beta"].mean(("chain", "draw")), [0.8, -0.5], atol=0.08)
    centre, low, high = least_squares(x, y, x, 0.9)
    assert np.allclose(mu.mean(0), centre, atol=0.05) and (low < high).all()
