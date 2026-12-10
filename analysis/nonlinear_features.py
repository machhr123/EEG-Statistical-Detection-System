"""
Phase 6B: time-domain (Hjorth, line length, zero crossings) and nonlinear
(ApEn, SampEn, permutation entropy, Higuchi) features.
Run after signal_statistics.py. Press Run. Finished patients are skipped.
"""
import math

import numpy as np
import pandas as pd

import data_reader as dr
import plot_raw as pr
import preprocessing as pp
import signal_statistics as ss

CACHE = dr.OUT / "advanced"
N = pp.WINDOW_S * pp.FS
N_NONLINEAR = 20            # windows per patient for the slow features
M, R_FACTOR = 2, 0.2        # entropy: template length and tolerance r = 0.2*std
PE_ORDER = 4
KMAX = 8


def time_features(x):
    """x: ... x samples."""
    dx = np.diff(x, axis=-1)
    ddx = np.diff(dx, axis=-1)
    var0, var1, var2 = x.var(axis=-1), dx.var(axis=-1), ddx.var(axis=-1)
    mobility = np.sqrt(var1 / var0)
    centred = x - x.mean(axis=-1, keepdims=True)
    crossings = np.sum(np.signbit(centred[..., 1:]) != np.signbit(centred[..., :-1]), axis=-1)
    return {
        "zero_cross_rate": crossings / pp.WINDOW_S,          # per second
        "line_length": np.abs(dx).sum(axis=-1),              # = waveform length
        "hjorth_activity": var0,
        "hjorth_mobility": mobility,
        "hjorth_complexity": np.sqrt(var2 / var1) / mobility,
    }


def _distances(x, m, count):
    """Chebyshev distance between all pairs of templates of length m."""
    templates = np.lib.stride_tricks.sliding_window_view(x, m)[:count]
    return np.abs(templates[:, None, :] - templates[None, :, :]).max(axis=2)


def approximate_entropy(x, m=M, r_factor=R_FACTOR):
    r = r_factor * x.std()

    def phi(k):
        close = _distances(x, k, x.size - k + 1) <= r      # self-matches included
        return np.mean(np.log(close.mean(axis=1)))

    return phi(m) - phi(m + 1)


def sample_entropy(x, m=M, r_factor=R_FACTOR):
    r = r_factor * x.std()
    count = x.size - m                                     # same count for m and m+1
    b = np.sum(_distances(x, m, count) <= r) - count       # remove self-matches
    a = np.sum(_distances(x, m + 1, count) <= r) - count
    return -np.log(a / b) if a > 0 and b > 0 else np.nan


def permutation_entropy(x, order=PE_ORDER):
    patterns = np.argsort(np.lib.stride_tricks.sliding_window_view(x, order),
                          axis=1, kind="stable")
    codes = patterns @ (order ** np.arange(order))
    p = np.unique(codes, return_counts=True)[1] / codes.size
    return -np.sum(p * np.log(p)) / math.log(math.factorial(order))


def higuchi_fd(x, kmax=KMAX):
    n = x.size
    lengths = []
    for k in range(1, kmax + 1):
        curve = []
        for m in range(k):
            sub = x[m::k]
            steps = sub.size - 1
            curve.append(np.abs(np.diff(sub)).sum() * (n - 1) / (steps * k) / k)
        lengths.append(np.mean(curve))
    k = np.arange(1, kmax + 1)
    return np.polyfit(np.log(1.0 / k), np.log(lengths), 1)[0]


NONLINEAR = {"approx_entropy": approximate_entropy, "sample_entropy": sample_entropy,
             "perm_entropy": permutation_entropy, "higuchi_fd": higuchi_fd}


def process_patient(path, good_index):
    result = pp.preprocess(path)
    bad = result["bad"]
    names = [c for c, b in zip(dr.CHANNELS, bad) if not b]
    count = result["good_windows"].size
    # evenly spread over the recording, no hand picking
    pick = np.unique(np.linspace(0, good_index.size - 1, N_NONLINEAR).astype(int))
    tables = []
    for reference, key in (("average", "clean"), ("original", "filtered")):
        x = result[key][~bad][:, : count * N]
        x = x.reshape(len(names), count, N)[:, good_index]
        values = time_features(x)
        table = pd.DataFrame({k: np.median(v, axis=1) for k, v in values.items()})
        ptp = np.ptp(x, axis=2)
        table["ptp_variability"] = ptp.std(axis=1) / ptp.mean(axis=1)
        for name, function in NONLINEAR.items():
            table[name] = [np.nanmedian([function(w) for w in channel[pick]])
                           for channel in x]
        table.insert(0, "channel", names)
        table.insert(0, "reference", reference)
        tables.append(table)
    return pd.concat(tables)


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    split = pd.read_csv(dr.OUT / "split.csv")
    cohort = pr.adult_cohort()
    paths = {"P" + str(s)[:10]: p for s, p in zip(cohort["sha256"], cohort["path"])}
    everything = []
    for i, row in enumerate(split.itertuples(), 1):
        file = CACHE / f"{row.patient}.csv"
        if not file.exists():
            windows = pd.read_csv(ss.CACHE / f"{row.patient}.csv.gz",
                                  usecols=["window"])["window"].unique()
            process_patient(paths[row.patient], np.sort(windows)).to_csv(
                file, index=False, float_format="%.6g")
        table = pd.read_csv(file)
        table.insert(0, "group", row.group)
        table.insert(0, "patient", row.patient)
        everything.append(table)
        print(f"  {i}/{len(split)} done", end="\r")
    everything = pd.concat(everything, ignore_index=True)
    everything.to_csv(dr.OUT / "phase6b_patient_advanced.csv", index=False)
    print("\n\nSaved:", dr.OUT / "phase6b_patient_advanced.csv", everything.shape)
    columns = everything.columns[4:]
    print("Missing values:", int(everything[columns].isna().sum().sum()))
    print("\nRange check over all patients and channels:")
    print(everything[columns].describe().loc[["min", "50%", "max"]].T.round(3).to_string())


if __name__ == "__main__":
    main()
