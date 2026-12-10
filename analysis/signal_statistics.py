"""
Phase 5: basic statistics for every channel and 2 s window of every patient.
Needs data_reader.py, plot_raw.py, preprocessing.py. Press Run.
Patients already processed are skipped, so it is safe to stop and run again.
"""
import numpy as np
import pandas as pd
from scipy import stats

import data_reader as dr
import plot_raw as pr
import preprocessing as pp

CACHE = dr.OUT / "windows"          # window-level values, one file per patient
MIN_WINDOWS = 150                   # need at least 5 minutes of usable EEG
SEED = 2026
FEATURES = ["mean", "median", "variance", "std", "rms", "min", "max",
            "ptp", "skewness", "kurtosis", "iqr", "mean_abs_dev"]


def window_statistics(x):
    """x: channels x windows x samples. Each result: channels x windows."""
    mean = x.mean(axis=2)
    variance = x.var(axis=2, ddof=1)            # unbiased estimator (N-1)
    low, high = x.min(axis=2), x.max(axis=2)
    q75, q25 = np.percentile(x, [75, 25], axis=2)
    return {
        "mean": mean,
        "median": np.median(x, axis=2),
        "variance": variance,
        "std": np.sqrt(variance),
        "rms": np.sqrt(np.mean(x ** 2, axis=2)),
        "min": low,
        "max": high,
        "ptp": high - low,
        "skewness": stats.skew(x, axis=2),
        "kurtosis": stats.kurtosis(x, axis=2),  # excess: Gaussian = 0
        "iqr": q75 - q25,
        "mean_abs_dev": np.mean(np.abs(x - mean[..., None]), axis=2),
    }


def gap_times(path):
    """Positions (s, in joined-record time) where an EDF+D file has a time gap."""
    with open(path, "rb") as f:
        main = f.read(256)
        if not main[192:236].decode("latin-1").startswith("EDF+D"):
            return []
        header_bytes, n_records = int(main[184:192]), int(main[236:244])
        duration, ns = float(main[244:252]), int(main[252:256])
        block = f.read(ns * 256)
        labels = [block[i * 16:(i + 1) * 16].decode("latin-1").strip() for i in range(ns)]
        base = ns * 216
        samples = [int(block[base + i * 8: base + (i + 1) * 8]) for i in range(ns)]
        k = labels.index("EDF Annotations")
        offset, length = 2 * sum(samples[:k]), 2 * samples[k]
        record_bytes = 2 * sum(samples)
        # only the records that overlap the part we analyse
        last = min(n_records, int((dr.SKIP_S + dr.SEGMENT_S) / duration) + 2)
        gaps, previous = [], None
        for r in range(last):
            f.seek(header_bytes + r * record_bytes + offset)
            onset = float(f.read(length).split(b"\x14")[0])   # record start time
            if previous is not None and abs(onset - previous - duration) > 1e-3:
                gaps.append(r * duration)
            previous = onset
    return gaps


def remove_gap_windows(good, gaps):
    """Drop windows that touch a gap, plus 2 s around it (filter edge effect)."""
    good = good.copy()
    for g in gaps:
        t = g - dr.SKIP_S                       # time relative to segment start
        starts = np.arange(good.size) * pp.WINDOW_S
        good[(starts < t + 2) & (starts + pp.WINDOW_S > t - 2)] = False
    return good


def process_patient(path):
    """Return (window table, number of good windows, bad channels, gaps)."""
    result = pp.preprocess(path)
    bad = result["bad"]
    good = result["good_windows"] & pp.good_windows(result["filtered"], bad)
    gaps = gap_times(path)
    good = remove_gap_windows(good, gaps)
    n = pp.WINDOW_S * pp.FS
    index = np.flatnonzero(good)
    names = [c for c, b in zip(dr.CHANNELS, bad) if not b]
    tables = []
    for reference, key in (("average", "clean"), ("original", "filtered")):
        data = result[key][~bad]
        x = data[:, : good.size * n].reshape(len(names), good.size, n)[:, index]
        values = window_statistics(x)
        table = pd.DataFrame({
            "reference": reference,
            "channel": np.repeat(names, index.size),
            "window": np.tile(index, len(names)),
        })
        for name in FEATURES:
            table[name] = values[name].ravel()
        tables.append(table)
    return pd.concat(tables), index.size, int(bad.sum()), len(gaps)


def make_split(info):
    """Patient-wise 60/20/20 split, same proportions in both groups. Fixed once."""
    path = dr.OUT / "split.csv"
    if path.exists():
        return pd.read_csv(path)
    rng = np.random.default_rng(SEED)
    rows = []
    for group, part in info.groupby("group"):
        ids = rng.permutation(np.sort(part["patient"].to_numpy()))
        a, b = round(0.6 * len(ids)), round(0.8 * len(ids))
        for i, p in enumerate(ids):
            rows.append((p, group, "develop" if i < a else
                         "validate" if i < b else "test"))
    split = pd.DataFrame(rows, columns=["patient", "group", "set"])
    split.to_csv(path, index=False)
    return split


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    cohort = pr.adult_cohort()
    info = []
    for i, row in enumerate(cohort.itertuples(), 1):
        patient = "P" + str(row.sha256)[:10]    # anonymous code, no names
        file = CACHE / f"{patient}.csv.gz"
        meta = CACHE / f"{patient}.meta.csv"
        if not (file.exists() and meta.exists()):
            try:
                table, n_good, n_bad, n_gaps = process_patient(row.path)
                table.to_csv(file, index=False, float_format="%.6g")
                pd.DataFrame([{"patient": patient, "group": row.group,
                               "good_windows": n_good, "bad_channels": n_bad,
                               "gaps": n_gaps}]).to_csv(meta, index=False)
            except Exception as error:
                print(f"  {patient}: FAILED ({type(error).__name__}: {str(error)[:80]})")
                continue
        info.append(pd.read_csv(meta))
        print(f"  {i}/{len(cohort)} done", end="\r")

    info = pd.concat(info, ignore_index=True)
    info.to_csv(dr.OUT / "phase5_patients.csv", index=False)
    included = info[info["good_windows"] >= MIN_WINDOWS]

    # One value per patient, channel and feature: the MEDIAN over windows
    summary = []
    for p in included.itertuples():
        table = pd.read_csv(CACHE / f"{p.patient}.csv.gz")
        s = table.groupby(["reference", "channel"])[FEATURES].median().reset_index()
        s.insert(0, "group", p.group)
        s.insert(0, "patient", p.patient)
        summary.append(s)
    pd.concat(summary).to_csv(dr.OUT / "phase5_patient_statistics.csv", index=False)
    split = make_split(included)

    print("\n\n=== Phase 5 summary ===")
    print("Processed:", info["group"].value_counts().to_dict())
    print("Failed:", len(cohort) - len(info))
    print("Excluded (< 5 min usable):",
          info[info["good_windows"] < MIN_WINDOWS]["group"].value_counts().to_dict())
    print("Included:", included["group"].value_counts().to_dict())
    print("\nGood windows per patient:")
    print(info.groupby("group")["good_windows"].describe().round(1).to_string())
    print("\nPatients with gaps:", info[info["gaps"] > 0]["group"].value_counts().to_dict())
    print("Patients with bad channels:",
          info[info["bad_channels"] > 0]["group"].value_counts().to_dict())
    print("\nSplit:")
    print(pd.crosstab(split["group"], split["set"]).to_string())


if __name__ == "__main__":
    main()
