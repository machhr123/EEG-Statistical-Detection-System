"""
Phase 7: amplitude PDF/CDF, Gaussian fit, exceedance probability and
feature distributions. DEVELOP patients only.
Run after phases 5, 6 and 6B. Press Run.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import data_reader as dr
import plot_raw as pr
import preprocessing as pp
import signal_statistics as ss

CACHE = dr.OUT / "amplitude"
EDGES = np.arange(-300.0, 300.5, 1.0)        # amplitude bins in uV
THRESHOLDS = [25, 50, 100, 150]              # uV, for P(|x| > T)
COLORS = {"healthy": "tab:blue", "epileptic": "tab:red"}
FEATURES = ["average_theta_rel", "average_total_power",
            "average_median_freq", "average_spectral_entropy"]


def feature_table():
    """One row per patient, one column per feature (median over channels)."""
    split = pd.read_csv(dr.OUT / "split.csv")
    table = split.set_index("patient")
    for name in ("phase5_patient_statistics.csv", "phase6_patient_spectral.csv",
                 "phase6b_patient_advanced.csv"):
        data = pd.read_csv(dr.OUT / name).drop(columns=["group", "channel"])
        wide = data.groupby(["patient", "reference"]).median().unstack("reference")
        wide.columns = [f"{reference}_{feature}" for feature, reference in wide.columns]
        table = table.join(wide)
    cohort = pr.adult_cohort()
    born = pd.to_datetime(cohort["dob"], format="%d-%b-%Y", errors="coerce")
    recorded = pd.to_datetime(cohort["rec_date"], format="%d.%m.%y", errors="coerce")
    age = pd.Series(((recorded - born).dt.days / 365.25).to_numpy(),
                    index=["P" + str(s)[:10] for s in cohort["sha256"]])
    table["age"] = age.reindex(table.index)
    table = table.reset_index()
    table.to_csv(dr.OUT / "feature_table.csv", index=False)
    return table


def patient_amplitudes(path, windows):
    """Histogram and moments of all good samples (average reference)."""
    result = pp.preprocess(path)
    n = pp.WINDOW_S * pp.FS
    x = result["clean"][~result["bad"]]
    count = result["good_windows"].size
    x = x[:, : count * n].reshape(x.shape[0], count, n)[:, windows].ravel()
    mean, std = x.mean(), x.std()
    ordered = np.sort(x[::10])
    model = stats.norm.cdf(ordered, mean, std)
    empirical = np.arange(1, ordered.size + 1) / ordered.size
    return {
        "hist": np.histogram(x, bins=EDGES)[0] / x.size,
        "mean": mean, "variance": std ** 2,
        "excess_kurtosis": stats.kurtosis(x),
        "ks_distance": np.max(np.abs(empirical - model)),   # descriptive only
        "exceed": np.array([np.mean(np.abs(x) > t) for t in THRESHOLDS]),
        "gauss_exceed": np.array([2 * stats.norm.sf(t, 0, std) for t in THRESHOLDS]),
    }


def amplitude_analysis(split):
    CACHE.mkdir(parents=True, exist_ok=True)
    cohort = pr.adult_cohort()
    paths = {"P" + str(s)[:10]: p for s, p in zip(cohort["sha256"], cohort["path"])}
    results = {"healthy": [], "epileptic": []}
    develop = split[split["set"] == "develop"]
    for i, row in enumerate(develop.itertuples(), 1):
        file = CACHE / f"{row.patient}.npz"
        if not file.exists():
            windows = pd.read_csv(ss.CACHE / f"{row.patient}.csv.gz",
                                  usecols=["window"])["window"].unique()
            np.savez(file, **patient_amplitudes(paths[row.patient], np.sort(windows)))
        results[row.group].append(dict(np.load(file)))
        print(f"  {i}/{len(develop)} done", end="\r")
    return results


def plot_amplitudes(results):
    centres = (EDGES[:-1] + EDGES[1:]) / 2
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    rows = []
    for group, patients in results.items():
        color = COLORS[group]
        # every patient has equal weight
        pmf = np.mean([p["hist"] for p in patients], axis=0)
        variance = np.mean([p["variance"] for p in patients])
        gauss = stats.norm.pdf(centres, 0, np.sqrt(variance))
        axes[0].semilogy(centres, pmf, color=color, label=group)
        axes[0].semilogy(centres, gauss, color=color, linestyle="--",
                         label=f"{group} Gaussian fit")
        axes[1].plot(centres, np.cumsum(pmf), color=color, label=group)
        exceed = np.median([p["exceed"] for p in patients], axis=0)
        model = np.median([p["gauss_exceed"] for p in patients], axis=0)
        axes[2].semilogy(THRESHOLDS, exceed, "o-", color=color, label=group)
        axes[2].semilogy(THRESHOLDS, model, "x--", color=color, label=f"{group} Gaussian")
        for t, e, m in zip(THRESHOLDS, exceed, model):
            rows.append({"group": group, "threshold_uV": t,
                         "empirical_P": e, "gaussian_P": m})
        for key in ("variance", "excess_kurtosis", "ks_distance"):
            print(f"{group}: median {key} = {np.median([p[key] for p in patients]):.4g}")
    axes[0].set(title="Amplitude PDF", xlabel="µV", ylabel="density", ylim=(1e-7, 1))
    axes[1].set(title="Amplitude CDF", xlabel="µV", xlim=(-100, 100))
    axes[2].set(title="P(|x| > T), median patient", xlabel="T (µV)")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(pr.GRAPHS / "phase7_amplitude.png", dpi=200)
    pd.DataFrame(rows).to_csv(dr.OUT / "phase7_exceedance.csv", index=False)


def plot_features(table):
    develop = table[table["set"] == "develop"]
    fig, axes = plt.subplots(len(FEATURES), 3, figsize=(15, 3.2 * len(FEATURES)))
    rows = []
    for row, feature in zip(axes, FEATURES):
        for group, color in COLORS.items():
            x = np.sort(develop.loc[develop["group"] == group, feature].dropna())
            grid = np.linspace(x.min(), x.max(), 200)
            row[0].hist(x, bins=12, density=True, alpha=0.35, color=color, label=group)
            row[0].plot(grid, stats.norm.pdf(grid, x.mean(), x.std(ddof=1)), color=color)
            row[1].step(x, np.arange(1, x.size + 1) / x.size, color=color)
            row[1].plot(grid, stats.norm.cdf(grid, x.mean(), x.std(ddof=1)),
                        color=color, linestyle="--")
            (q, ordered), (slope, intercept, _) = stats.probplot(x)
            row[2].plot(q, (ordered - intercept) / slope, ".", color=color)
            rows.append({"feature": feature, "group": group,
                         "mean": x.mean(), "variance": x.var(ddof=1),
                         "shapiro_p_raw": stats.shapiro(x).pvalue,
                         "shapiro_p_log": stats.shapiro(np.log(x)).pvalue
                         if x.min() > 0 else np.nan})
        row[0].set_title(f"{feature}: PDF")
        row[1].set_title("CDF (solid empirical, dashed Gaussian)")
        row[2].plot([-2.5, 2.5], [-2.5, 2.5], color="gray")
        row[2].set_title("Q-Q plot")
        row[0].legend()
    fig.tight_layout()
    fig.savefig(pr.GRAPHS / "phase7_features.png", dpi=150)
    out = pd.DataFrame(rows)
    out.to_csv(dr.OUT / "phase7_gaussian_check.csv", index=False)
    print("\n=== Gaussian check (Shapiro-Wilk p; small p = not Gaussian) ===")
    print(out.round(4).to_string(index=False))


def main():
    pr.GRAPHS.mkdir(parents=True, exist_ok=True)
    table = feature_table()
    results = amplitude_analysis(pd.read_csv(dr.OUT / "split.csv"))
    print()
    plot_amplitudes(results)
    plot_features(table)
    plt.show()


if __name__ == "__main__":
    main()
