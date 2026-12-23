"""The scikit-learn diabetes data: 442 patients, 10 measurements, one score."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.datasets import load_diabetes

NAMES = {
    "age": "Age",
    "sex": "Sex",
    "bmi": "Body mass index",
    "bp": "Blood pressure",
    "s1": "Total cholesterol",
    "s2": "LDL cholesterol",
    "s3": "HDL cholesterol",
    "s4": "Cholesterol / HDL",
    "s5": "Log triglycerides",
    "s6": "Blood sugar",
}


def load_patients() -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Measurements in their original units, the score one year later, and the names."""
    bunch = load_diabetes(scaled=False)
    return bunch.data.astype(float), bunch.target.astype(float), [NAMES[n] for n in bunch.feature_names]


@dataclass(frozen=True)
class Scaler:
    """Centre and spread of the training patients only, so held-out patients stay unseen."""

    x_mean: np.ndarray
    x_std: np.ndarray
    y_mean: float
    y_std: float

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray) -> Scaler:
        return cls(x.mean(0), x.std(0), float(y.mean()), float(y.std()))

    def scale_x(self, x: np.ndarray) -> np.ndarray:
        return (x - self.x_mean) / self.x_std

    def scale_y(self, y: np.ndarray) -> np.ndarray:
        return (y - self.y_mean) / self.y_std

    def score(self, y_scaled: np.ndarray) -> np.ndarray:
        """Back to the units of the disease score."""
        return y_scaled * self.y_std + self.y_mean
