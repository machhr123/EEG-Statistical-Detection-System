"""
Phase 6: power, energy and frequency features for every good 2 s window.
Run AFTER signal_statistics.py. Press Run. Finished patients are skipped.
Graphs use DEVELOP patients only, so test patients stay unseen.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import signal

import data_reader as dr
import plot_raw as pr
import preprocessing as pp
import signal_statistics as ss

CACHE = dr.OUT / "spectra"
N = pp.WINDOW_S * pp.FS                        # 250 samples
BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13),
         "beta": (13, 30), "gamma": (30, 45)}
FMIN, FMAX = 0.5, 45.0


def periodograms(x):
    """Hann-windowed periodogram of each window (last axis). Units: uV^2/Hz."""
    return signal.periodogram(x, fs=pp.FS, window="hann", detrend="constant",
                              scaling="density", axis=-1)


def spectral_features(f, psd):
    """psd: ... x frequencies. Returns a dict of arrays with that leading shape."""
    keep = (f >= FMIN) & (f <= FMAX)
    f, psd = f[keep], psd[..., keep]
    df = f[1] - f[0]
    total = psd.sum(axis=-1) * df
    p = psd / psd.sum(axis=-1, keepdims=True)       # spectrum as a probability mass
    out = {"total_power": total}

    for name, (lo, hi) in BANDS.items():
        band = (f >= lo) & ((f < hi) if name != "gamma" else (f <= hi))
        power = psd[..., band].sum(axis=-1) * df
        out[f"{name}_abs"] = power
        out[f"{name}_rel"] = power / total

    out["delta_alpha"] = out["delta_abs"] / out["alpha_abs"]
    out["theta_beta"] = out["theta_abs"] / out["beta_abs"]
    out["alpha_beta"] = out["alpha_abs"] / out["beta_abs"]

    centroid = (p * f).sum(axis=-1)                 # also called mean frequency
    out["peak_freq"] = f[psd.argmax(axis=-1)]
    out["centroid"] = centroid
    out["bandwidth"] = np.sqrt((p * (f - centroid[..., None]) ** 2).sum(axis=-1))
    cdf = np.cumsum(p, axis=-1)
    for name, q in (("median_freq", 0.5), ("rolloff85", 0.85), ("sef95", 0.95)):
        index = np.minimum((cdf < q).sum(axis=-1), f.size - 1)
        out[name] = f[index]
    out["spectral_entropy"] = -(p * np.log(p + 1e-30)).sum(axis=-1) / np.log(f.size)
    out["flatness"] = np.exp(np.log(psd + 1e-30).mean(axis=-1)) / psd.mean(axis=-1)
    return out


def process_patient(path, good_index):
    result = pp.preprocess(path)
    bad = result["bad"]
    names = [c for c, b in zip(dr.CHANNELS, bad) if not b]
    count = result["good_windows"].size
    rows, psds = [], {}
    for reference, key in (("average", "clean"), ("original", "filtered")):
        x = result[key][~bad][:, : count * N]
        x = x.reshape(len(names), count, N)[:, good_index]
        f, psd = periodograms(x)
        values = spectral_features(f, psd)
        power = np.mean(x ** 2, axis=-1)            # average power, uV^2
        values["avg_power"] = power
        values["energy"] = power * pp.WINDOW_S      # energy, uV^2 s
        # one value per patient and channel: median over windows
        table = pd.DataFrame({k: np.median(v, axis=1) for k, v in values.items()})
        table.insert(0, "channel", names)
        table.insert(0, "reference", reference)
        rows.append(table)
        psds[reference] = psd.mean(axis=1).mean(axis=0)   # Welch, then channel mean
    return pd.concat(rows), f, psds


def plot_psd(data, f):
    plt.figure(figsize=(10, 5))
    keep = (f >= FMIN) & (f <= FMAX)
    for group, color in (("healthy", "tab:blue"), ("epileptic", "tab:red")):
        stack = np.array(data[group])[:, keep]
        low, mid, high = np.percentile(stack, [25, 50, 75], axis=0)
        plt.semilogy(f[keep], mid, color=color, label=f"{group} (n={len(stack)})")
        plt.fill_between(f[keep], low, high, color=color, alpha=0.2)
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("PSD (µV²/Hz)")
    plt.title("Welch PSD, develop set: median and interquartile range across patients")
    plt.legend()
    plt.tight_layout()
    plt.savefig(pr.GRAPHS / "phase6_psd.png", dpi=200)


def plot_bands(table):
    columns = [f"{b}_rel" for b in BANDS]
    per_patient = (table[table["reference"] == "average"]
                   .groupby(["patient", "group"])[columns].mean().reset_index())
    long = per_patient.melt(["patient", "group"], var_name="band", value_name="power")
    long["band"] = long["band"].str.replace("_rel", "")
    plt.figure(figsize=(10, 5))
    sns.boxplot(data=long, x="band", y="power", hue="group",
                hue_order=["healthy", "epileptic"])
    plt.ylabel("Relative power")
    plt.title("Relative band power, develop set (one point per patient)")
    plt.tight_layout()
    plt.savefig(pr.GRAPHS / "phase6_band_power.png", dpi=200)


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    pr.GRAPHS.mkdir(parents=True, exist_ok=True)
    split = pd.read_csv(dr.OUT / "split.csv")
    cohort = pr.adult_cohort()
    paths = {"P" + str(s)[:10]: p for s, p in zip(cohort["sha256"], cohort["path"])}

    everything, psd_by_group = [], {"healthy": [], "epileptic": []}
    for i, row in enumerate(split.itertuples(), 1):
        table_file = CACHE / f"{row.patient}.csv"
        psd_file = CACHE / f"{row.patient}.npz"
        if not (table_file.exists() and psd_file.exists()):
            windows = pd.read_csv(ss.CACHE / f"{row.patient}.csv.gz",
                                  usecols=["window"])["window"].unique()
            table, f, psds = process_patient(paths[row.patient], np.sort(windows))
            table.to_csv(table_file, index=False, float_format="%.6g")
            np.savez(psd_file, f=f, **psds)
        table = pd.read_csv(table_file)
        table.insert(0, "group", row.group)
        table.insert(0, "patient", row.patient)
        everything.append(table)
        saved = np.load(psd_file)
        if row.set == "develop":
            psd_by_group[row.group].append(saved["average"])
        print(f"  {i}/{len(split)} done", end="\r")

    everything = pd.concat(everything, ignore_index=True)
    everything.to_csv(dr.OUT / "phase6_patient_spectral.csv", index=False)
    develop = everything[everything["patient"].isin(
        split.loc[split["set"] == "develop", "patient"])]

    plot_psd(psd_by_group, saved["f"])
    plot_bands(develop)

    show = [f"{b}_rel" for b in BANDS] + ["total_power", "median_freq",
                                          "spectral_entropy", "delta_alpha"]
    per_patient = (develop[develop["reference"] == "average"]
                   .groupby(["group", "patient"])[show].mean())
    print("\n\n=== DEVELOP set: median across patients (average reference) ===")
    print(per_patient.groupby("group").median().T.round(3).to_string())
    check = (everything["total_power"] / everything["avg_power"]).median()
    print(f"\nSanity check, spectral power / time-domain power (median): {check:.2f}")
    plt.show()


if __name__ == "__main__":
    main()
