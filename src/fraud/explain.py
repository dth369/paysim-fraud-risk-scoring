"""SHAP explanations: why was this transaction flagged?"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap


def _positive_class(values) -> np.ndarray:
    """SHAP returns either one array or one per class; keep the fraud class."""
    if isinstance(values, list):
        values = values[1]
    values = np.asarray(values)
    return values[..., 1] if values.ndim == 3 else values


class Explainer:
    def __init__(self, model):
        self._explainer = shap.TreeExplainer(model)

    def top_reasons(self, x: pd.DataFrame, k: int = 3) -> list[dict]:
        """Top-k features pushing the first row of `x` towards fraud (impact > 0, log-odds)."""
        impacts = _positive_class(self._explainer.shap_values(x))[0]
        order = np.argsort(-impacts)[:k]
        return [
            {"feature": x.columns[i], "value": float(x.iloc[0, i]), "impact": float(impacts[i])}
            for i in order if impacts[i] > 0
        ]


def save_shap_summary(model, X: pd.DataFrame, out_path: Path, max_rows: int = 5000) -> None:
    sample = X.sample(min(len(X), max_rows), random_state=42)
    values = _positive_class(shap.TreeExplainer(model).shap_values(sample))
    shap.summary_plot(values, sample, show=False)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close("all")
