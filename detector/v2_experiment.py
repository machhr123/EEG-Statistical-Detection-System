"""
Phase 11B: improved detector (v2), judged by patient-wise cross-validation.
RUN THIS FILE after analysis/wavelet_features.py.

Rules kept on purpose:
  * only DEVELOP + VALIDATE patients are used. TEST patients are never read here.
  * inside every CV fold, log choice, feature selection, mean and covariance are
    estimated from the training patients of that fold only (no leakage).
  * v1 (C3) results stay as they are; this file only adds exploratory v2 results.
"""
import numpy as np
import pandas as pd
from scipy import stats

from common import auc, dr, feature_columns, load_features

SEED = 2026
FOLDS, REPEATS, BOOT = 5, 20, 500
MAX_CORRELATION = 0.7
SHRINK = 0.1
PFA_LEVELS = [0.05, 0.10, 0.20, 0.30]
MAX_AGE_GAP = 5.0                 # years, for the age-matched check

# name: (feature set, covariance, number of features)
CONFIGS = {
    "v1_perclass_k4": ("v1", "perclass", 4),     # same recipe as C3, but under CV
    "v1_pooled_k4": ("v1", "pooled", 4),
    "v1_pooled_k6": ("v1", "pooled", 6),
    "wavelet_pooled_k4": ("wav", "pooled", 4),
    "all_pooled_k4": ("all", "pooled", 4),
    "all_pooled_k6": ("all", "pooled", 6),
}


# ---------- fitting on training patients only ----------
def fit(train, columns, kind, k):
    y = (train["group"] == "epileptic").to_numpy()
    use_log = {}
    for f in columns:
        x = train[f].dropna()
        use_log[f] = bool(x.min() > 0 and abs(stats.skew(np.log(x))) < abs(stats.skew(x)))
    data = prepare(train, columns, use_log)
    fill = data.median()
    data = data.fillna(fill)
    strength = {f: abs(auc(data.loc[~y, f], data.loc[y, f]) - 0.5)
                for f in columns if data[f].std() > 0}
    correlation = data.corr(method="spearman").abs()
    chosen = []
    for f in sorted(strength, key=strength.get, reverse=True):
        if all(correlation.loc[f, g] < MAX_CORRELATION for g in chosen):
            chosen.append(f)
        if len(chosen) == k:
            break
    x = data[chosen].to_numpy()
    m0, m1 = x[~y].mean(0), x[y].mean(0)
    c0, c1 = np.cov(x[~y], rowvar=False), np.cov(x[y], rowvar=False)
    n0, n1 = (~y).sum(), y.sum()
    if kind == "pooled":
        pooled = ((n0 - 1) * c0 + (n1 - 1) * c1) / (n0 + n1 - 2)
        c0 = c1 = pooled
    c0, c1 = shrink(c0), shrink(c1)
    return {"features": chosen, "log": {f: use_log[f] for f in chosen},
            "fill": {f: float(fill[f]) for f in chosen},
            "m0": m0, "m1": m1, "c0": c0, "c1": c1}


def shrink(c):
    c = np.atleast_2d(c)
    return (1 - SHRINK) * c + SHRINK * np.diag(np.diag(c))


def prepare(table, columns, use_log):
    out = table[columns].astype(float).copy()
    for f in columns:
        if use_log.get(f):
            out[f] = np.log(out[f].where(out[f] > 0))
    return out


def score(model, table):
    """log-likelihood ratio ln p(x|H1) - ln p(x|H0)."""
    f = model["features"]
    x = prepare(table, f, model["log"]).fillna(model["fill"]).to_numpy()
    lp1 = stats.multivariate_normal(model["m1"], model["c1"]).logpdf(x)
    lp0 = stats.multivariate_normal(model["m0"], model["c0"]).logpdf(x)
    return np.atleast_1d(lp1) - np.atleast_1d(lp0)


# ---------- repeated patient-wise CV ----------
def folds(y, rng):
    """Stratified folds: each class dealt out evenly."""
    fold = np.empty(y.size, int)
    for label in (False, True):
        index = rng.permutation(np.flatnonzero(y == label))
        fold[index] = np.arange(index.size) % FOLDS
    return fold


def cross_validate(table, columns, kind, k, seed=SEED, age_only=False):
    y = (table["group"] == "epileptic").to_numpy()
    oof = np.zeros((REPEATS, y.size))
    used = []
    for r in range(REPEATS):
        fold = folds(y, np.random.default_rng(seed + r))
        for i in range(FOLDS):
            train, test = table[fold != i], table[fold == i]
            if age_only:
                a = train["age"]
                sign = 1 if a[train["group"] == "epileptic"].median() > a[train["group"] == "healthy"].median() else -1
                oof[r, fold == i] = sign * test["age"].fillna(a.median()).to_numpy()
                continue
            model = fit(train, columns, kind, k)
            oof[r, fold == i] = score(model, test)
            used += model["features"]
    return y, oof, used


def summarise(y, oof, rng):
    per_repeat = np.array([auc(s[~y], s[y]) for s in oof])
    boot = []
    for _ in range(BOOT):
        index = rng.integers(0, y.size, y.size)
        if y[index].all() or (~y[index]).all():
            continue
        boot.append(np.mean([auc(s[index][~y[index]], s[index][y[index]]) for s in oof]))
    return per_repeat.mean(), per_repeat.std(), np.percentile(boot, [2.5, 97.5])


def pd_at_pfa(y, oof):
    rows = []
    for pfa in PFA_LEVELS:
        values = []
        for s in oof:
            h0 = np.sort(s[~y])
            gamma = h0[h0.size - 1 - int(np.floor(pfa * h0.size))]
            values.append(np.mean(s[y] > gamma))
        rows.append((pfa, np.mean(values)))
    return rows


def age_matched(table):
    """Greedy 1:1 nearest-age pairs, epileptic -> healthy, gap <= MAX_AGE_GAP years."""
    t = table.dropna(subset=["age"])
    healthy = t[t["group"] == "healthy"].copy()
    keep = []
    for row in t[t["group"] == "epileptic"].sort_values("age").itertuples():
        if healthy.empty:
            break
        gap = (healthy["age"] - row.age).abs()
        if gap.min() <= MAX_AGE_GAP:
            j = gap.idxmin()
            keep += [row.Index, j]
            healthy = healthy.drop(j)
    return t.loc[keep]


def main():
    table = load_features()
    wavelet = pd.read_csv(dr.OUT / "phase11_patient_wavelet.csv")
    table = table.merge(wavelet, on="patient", how="left")
    table = table[table["set"].isin(["develop", "validate"])].reset_index(drop=True)
    assert "test" not in set(table["set"]), "test patients must not be used"
    v1 = feature_columns(table)
    wav = [c for c in table.columns if c.startswith("wav_")]
    sets = {"v1": v1, "wav": wav, "all": v1 + wav}
    print(f"Patients used: {len(table)} (healthy {(table.group == 'healthy').sum()}, "
          f"epileptic {(table.group == 'epileptic').sum()}); {len(v1)} old + {len(wav)} new features")
    rng = np.random.default_rng(SEED)

    results, frequency, curves = [], [], {}
    for name, (fs, kind, k) in CONFIGS.items():
        y, oof, used = cross_validate(table, sets[fs], kind, k)
        mean, sd, ci = summarise(y, oof, rng)
        results.append((name, mean, sd, ci[0], ci[1]))
        curves[name] = pd_at_pfa(y, oof)
        counts = pd.Series(used).value_counts() / (FOLDS * REPEATS)
        frequency += [(name, f, round(v, 3)) for f, v in counts.items()]
        print(f"  {name:20s} AUC {mean:.3f} (sd over repeats {sd:.3f}, patient-bootstrap CI {ci[0]:.3f}-{ci[1]:.3f})")
    y, oof, _ = cross_validate(table, [], "", 0, age_only=True)
    mean, sd, ci = summarise(y, oof, rng)
    results.append(("age_only", mean, sd, ci[0], ci[1]))
    print(f"  {'age_only':20s} AUC {mean:.3f} (CI {ci[0]:.3f}-{ci[1]:.3f})")

    out = pd.DataFrame(results, columns=["config", "cv_auc", "sd_over_repeats", "ci_low", "ci_high"])
    out.round(3).to_csv(dr.OUT / "phase11_cv_results.csv", index=False)
    pd.DataFrame(frequency, columns=["config", "feature", "selected_fraction"]).to_csv(
        dr.OUT / "phase11_feature_frequency.csv", index=False)
    rows = [(n, p, round(v, 3)) for n, c in curves.items() for p, v in c]
    pd.DataFrame(rows, columns=["config", "pfa", "pd"]).to_csv(
        dr.OUT / "phase11_pd_at_pfa.csv", index=False)

    # age-matched sensitivity check for the best EEG config (chosen by CV AUC)
    best = out[out["config"] != "age_only"].sort_values("cv_auc").iloc[-1]["config"]
    fs, kind, k = CONFIGS[best]
    sub = age_matched(table)
    y, oof, _ = cross_validate(sub.reset_index(drop=True), sets[fs], kind, k)
    mean, sd, ci = summarise(y, oof, rng)
    ages = sub.groupby("group")["age"].median().round(1).to_dict()
    pd.DataFrame([(best, len(sub), ages.get("healthy"), ages.get("epileptic"), round(mean, 3),
                   round(ci[0], 3), round(ci[1], 3))],
                 columns=["config", "n_patients", "median_age_healthy", "median_age_epileptic",
                          "cv_auc", "ci_low", "ci_high"]).to_csv(
        dr.OUT / "phase11_age_matched.csv", index=False)
    print(f"\nBest by CV: {best}")
    print(f"Age-matched subset: n={len(sub)}, median ages {ages}, CV AUC {mean:.3f} ({ci[0]:.3f}-{ci[1]:.3f})")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    err = np.array([out["cv_auc"] - out["ci_low"], out["ci_high"] - out["cv_auc"]])
    ax[0].barh(out["config"], out["cv_auc"], xerr=err, color="#1f77b4")
    ax[0].axvline(0.5, color="k", ls=":")
    ax[0].set_xlabel("Cross-validated AUC (develop + validate)")
    ax[0].set_title("v1 vs v2 detectors, patient-wise CV")
    for n, c in curves.items():
        ax[1].plot([p for p, _ in c], [v for _, v in c], marker="o", label=n)
    ax[1].set_xlabel("Pfa"); ax[1].set_ylabel("Pd"); ax[1].legend(fontsize=7)
    ax[1].set_title("Pd at fixed Pfa (out-of-fold)")
    plt.tight_layout()
    dr_graphs = dr.OUT.parent / "graphs"
    dr_graphs.mkdir(exist_ok=True)
    fig.savefig(dr_graphs / "phase11_cv_auc.png", dpi=150)
    print("Saved results/tables/phase11_*.csv and results/graphs/phase11_cv_auc.png")


if __name__ == "__main__":
    main()
