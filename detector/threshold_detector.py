"""
Phase 9, part 1: feature preparation, threshold rules.
Used by likelihood_ratio.py (run that file, not this one).
Convention: every detector gives a score T; decide H1 if T > gamma.
"""
import numpy as np
from scipy import stats

from common import auc, feature_columns

N_FEATURES = 4          # fixed before looking at validation results
MAX_CORRELATION = 0.7


def fit_preparation(develop):
    """Choose log transforms and features using DEVELOP patients only."""
    columns = feature_columns(develop)
    use_log, filled = {}, {}
    for f in columns:
        x = develop[f].dropna()
        use_log[f] = bool(x.min() > 0 and abs(stats.skew(np.log(x))) < abs(stats.skew(x)))
    data = transform(develop, columns, use_log)
    filled = data.median()
    data = data.fillna(filled)
    labels = (develop["group"] == "epileptic").to_numpy()
    strength = {f: abs(auc(data.loc[~labels, f], data.loc[labels, f]) - 0.5)
                for f in columns if data[f].std() > 0}
    correlation = data.corr(method="spearman").abs()
    chosen = []
    for f in sorted(strength, key=strength.get, reverse=True):
        if all(correlation.loc[f, g] < MAX_CORRELATION for g in chosen):
            chosen.append(f)
        if len(chosen) == N_FEATURES:
            break
    return {"features": chosen,
            "log": {f: use_log[f] for f in chosen},
            "fill": {f: float(filled[f]) for f in chosen}}


def transform(table, columns, use_log):
    out = table[columns].astype(float).copy()
    for f in columns:
        if use_log[f]:
            out[f] = np.log(out[f].where(out[f] > 0))
    return out


def matrix(table, preparation):
    data = transform(table, preparation["features"], preparation["log"])
    return data.fillna(preparation["fill"]).to_numpy()


def np_threshold(h0_scores, pfa):
    """Smallest observed gamma with at most a fraction pfa of H0 scores above it."""
    s = np.sort(h0_scores)
    allowed = int(np.floor(pfa * s.size))
    return float(s[s.size - 1 - allowed])


def youden_threshold(h0_scores, h1_scores):
    """gamma that maximises Pd - Pfa."""
    s = np.unique(np.r_[h0_scores, h1_scores])
    candidates = (s[:-1] + s[1:]) / 2
    j = [np.mean(h1_scores > g) - np.mean(h0_scores > g) for g in candidates]
    return float(candidates[int(np.argmax(j))])
