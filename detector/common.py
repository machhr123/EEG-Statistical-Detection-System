"""Shared helpers for the detector scripts."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import data_reader as dr      # noqa: E402
import plot_raw as pr         # noqa: E402


def load_features():
    path = dr.OUT / "feature_table.csv"
    if not path.exists():
        raise FileNotFoundError("Run analysis/probability_analysis.py first")
    return pd.read_csv(path)


def feature_columns(table):
    return [c for c in table.columns if c.startswith(("average_", "original_"))]


def auc(score_h0, score_h1):
    """AUC = P(score of H1 patient > score of H0 patient), ties count half."""
    difference = np.asarray(score_h1)[:, None] - np.asarray(score_h0)[None, :]
    return float(np.mean(difference > 0) + 0.5 * np.mean(difference == 0))
