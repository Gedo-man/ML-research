#!/usr/bin/env python3
"""Fit the Bayesian regression and test its ranges on held-out patients."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from diabetes_regression.config import load_config
from diabetes_regression.data import Scaler, load_patients
from diabetes_regression.evaluate import inside, interval, least_squares, log_density
from diabetes_regression.model import predict, sample


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/diabetes_regression.yaml")
    cfg = load_config(parser.parse_args().config)
    settings = {k: cfg[k] for k in ("draws", "tune", "chains", "target_accept", "seed")}
    level = cfg["range_level"]
    out = Path(cfg["results_dir"])
    out.mkdir(parents=True, exist_ok=True)
    x, y, names = load_patients()
    rng = np.random.default_rng(cfg["seed"])
    n = len(y)

    # Each patient is predicted once, by a model that was fitted without them.
    patients = pd.DataFrame({"patient": range(1, n + 1), "score": y})
    covered = {lv: np.zeros(n, bool) for lv in cfg["levels"]}
    worst = {"r_hat": 0.0, "ess": np.inf, "divergences": 0}

    def check(idata: az.InferenceData) -> pd.DataFrame:
        table = az.summary(idata, var_names=["alpha", "beta", "sigma"], hdi_prob=0.95, round_to="none")
        worst["r_hat"] = max(worst["r_hat"], float(table["r_hat"].max()))
        worst["ess"] = min(worst["ess"], float(table[["ess_bulk", "ess_tail"]].min().min()))
        worst["divergences"] += int(idata.sample_stats["diverging"].sum())
        return table

    for train, test in KFold(cfg["folds"], shuffle=True, random_state=cfg["seed"]).split(x):
        scaler = Scaler.fit(x[train], y[train])
        x_train, x_test = scaler.scale_x(x[train]), scaler.scale_x(x[test])
        idata = sample(x_train, scaler.scale_y(y[train]), **settings)
        check(idata)
        draws, mu, sigma = predict(idata, x_test, rng)
        scores = scaler.score(draws)
        low, high = interval(scores, level)
        patients.loc[test, ["predicted", "low", "high"]] = np.column_stack([scaler.score(mu).mean(0), low, high])
        patients.loc[test, "log_density"] = log_density(scaler.scale_y(y[test]), mu, sigma) - np.log(scaler.y_std)
        for lv in cfg["levels"]:
            covered[lv][test] = inside(y[test], *interval(scores, lv))
        patients.loc[test, ["ls", "ls_low", "ls_high"]] = np.column_stack(least_squares(x_train, y[train], x_test, level))
        # Baseline: ignore the measurements and use the spread of the training scores.
        tail = (1 - level) / 2
        patients.loc[test, ["mean", "mean_low", "mean_high"]] = [y[train].mean(), *np.quantile(y[train], [tail, 1 - tail])]

    patients.round(4).to_csv(out / "diabetes_patients.csv", index=False)
    pd.DataFrame([{"level": lv, "inside": covered[lv].mean()} for lv in cfg["levels"]]).round(4).to_csv(out / "diabetes_coverage.csv", index=False)

    def score_of(centre: str, low: str, high: str) -> dict[str, float]:
        p = patients
        return {
            "rmse": float(np.sqrt(((p.score - p[centre]) ** 2).mean())),
            "inside": float(inside(p.score, p[low], p[high]).mean()),
            "width": float((p[high] - p[low]).mean()),
        }

    # Is the range equally good for low and high predictions?
    group = pd.qcut(patients.predicted, 3, labels=["low", "middle", "high"])
    ok = pd.Series(inside(patients.score, patients.low, patients.high))
    by_group = {k: float(v) for k, v in ok.groupby(group, observed=True).mean().items()}

    # The effects shown on the website come from one fit on all patients.
    scaler = Scaler.fit(x, y)
    full = check(sample(scaler.scale_x(x), scaler.scale_y(y), **settings))
    effects = full.loc[[f"beta[{i}]" for i in range(len(names))], ["mean", "hdi_2.5%", "hdi_97.5%"]] * scaler.y_std
    effects.columns = ["mean", "low", "high"]
    effects.insert(0, "measurement", names)
    effects.round(3).to_csv(out / "diabetes_effects.csv", index=False)

    result = {
        "settings": cfg,
        "patients": n,
        "score_range": [float(y.min()), float(y.max())],
        "bayesian": {**score_of("predicted", "low", "high"), "log_density": float(patients.log_density.mean())},
        "least_squares": score_of("ls", "ls_low", "ls_high"),
        "average_only": score_of("mean", "mean_low", "mean_high"),
        "inside_by_predicted_score": by_group,
        "sampler": worst,
    }
    (out / "diabetes_results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
