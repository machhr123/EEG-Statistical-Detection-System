"""
Phase 2: read ONE recording safely and check its signal quality.
Also checks whether age differs between the two groups (confounder).
Press the Run button in VS Code. Nothing in the dataset is modified.
"""
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.stats import mannwhitneyu

ROOT = Path(r"C:\Users\kanoj\Downloads\EEG\iitmandieegs_max")
OUT = Path("results/tables")

CHANNELS = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
            "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz"]
LABELS = [f"EEG {c}-REF" for c in CHANNELS]   # names used by the main setup

EXAMPLE = 0          # which recording to inspect (change to look at another one)
SKIP_S = 60          # ignore the first minute (electrode setup)
SEGMENT_S = 600      # read at most 10 minutes
WINDOW_S = 2         # quality-check window
FLAT_UV = 1.0        # peak-to-peak below this = flat
LARGE_UV = 500.0     # peak-to-peak above this = suspicious


def edf_header(path):
    """Labels, units, physical limits and type from the EDF header."""
    with open(path, "rb") as f:
        main = f.read(256)
        ns = int(main[252:256])
        block = f.read(ns * 256)

    def column(start, width):
        base = start * ns
        return [block[base + i * width: base + (i + 1) * width].decode("latin-1").strip()
                for i in range(ns)]

    # start = bytes per signal that come before this field
    labels, units = column(0, 16), column(96, 8)
    pmin, pmax = column(104, 8), column(112, 8)
    dmin, dmax = column(120, 8), column(128, 8)
    info = {l: {"unit": u, "pmin": float(a), "pmax": float(b),
                "dmin": float(c), "dmax": float(d)}
            for l, u, a, b, c, d in zip(labels, units, pmin, pmax, dmin, dmax)}
    return main[192:236].decode("latin-1").strip(), info


def load_cohort():
    """Recordings from the main setup that contain all 19 channels."""
    manifest = pd.read_csv(ROOT / "manifest.csv").rename(
        columns={"n_channels": "n_channel"})
    paths = {p.name.lower(): p for p in ROOT.rglob("*")
             if p.suffix.lower() == ".edf"}
    manifest["path"] = manifest["dest"].map(
        lambda d: paths.get(str(d).replace("\\", "/").split("/")[-1].lower()))
    keep = []
    for path in manifest["path"]:
        keep.append(path is not None and set(LABELS) <= set(edf_header(path)[1]))
    return manifest[keep].reset_index(drop=True)


def age_check(cohort):
    """Age = recording date - date of birth. Compare the two groups."""
    born = pd.to_datetime(cohort["dob"], format="%d-%b-%Y", errors="coerce")
    recorded = pd.to_datetime(cohort["rec_date"], format="%d.%m.%y", errors="coerce")
    age = (recorded - born).dt.days / 365.25
    age = age.where(age.between(0, 110))
    table = age.groupby(cohort["group"]).describe().round(1)
    print("\n=== Age (years) in main cohort ===")
    print(table.to_string())
    e = age[cohort["group"] == "epileptic"].dropna()
    h = age[cohort["group"] == "healthy"].dropna()
    if len(e) and len(h):
        u, p = mannwhitneyu(e, h, alternative="two-sided")
        # U/(n1*n2) = P(random epileptic patient is older than random healthy one)
        print(f"Mann-Whitney p = {p:.3g}, AUC of age alone = {u / (len(e) * len(h)):.2f}")
    table.to_csv(OUT / "phase2_age.csv")


def read_segment(path):
    """Read only the 19 EEG channels and only one segment (low memory)."""
    raw = mne.io.read_raw_edf(path, include=LABELS, preload=False, verbose="ERROR")
    raw.reorder_channels(LABELS)
    fs = raw.info["sfreq"]
    total_s = raw.n_times / fs
    start_s = SKIP_S if total_s > SKIP_S + WINDOW_S else 0
    start = int(start_s * fs)
    stop = min(raw.n_times, start + int(SEGMENT_S * fs))
    data_uv = raw.get_data(start=start, stop=stop) * 1e6   # MNE gives volts
    return data_uv, fs, total_s


def quality_table(data_uv, fs, header):
    """One row of quality measures per channel."""
    n = int(WINDOW_S * fs)
    n_win = data_uv.shape[1] // n
    rows = []
    for name, label, x in zip(CHANNELS, LABELS, data_uv):
        info = header[label]
        windows = x[: n_win * n].reshape(n_win, n)
        ptp = np.ptp(windows, axis=1)
        # one digital step in physical units, converted to microvolts
        to_uv = {"uV": 1.0, "mV": 1000.0}.get(info["unit"], np.nan)
        step = (info["pmax"] - info["pmin"]) / (info["dmax"] - info["dmin"])
        low = min(info["pmin"], info["pmax"])
        high = max(info["pmin"], info["pmax"])
        clipped = (x <= (low + abs(step)) * to_uv) | (x >= (high - abs(step)) * to_uv)

        f, pxx = welch(x[np.isfinite(x)], fs=fs, nperseg=int(4 * fs))
        line = pxx[(f >= 48) & (f <= 52)].sum()
        eeg = pxx[(f >= 1) & (f <= 45)].sum()

        rows.append({
            "channel": name,
            "unit": info["unit"],
            "bad_samples_%": 100 * np.mean(~np.isfinite(x)),
            "std_uV": np.std(x),
            "flat_win_%": 100 * np.mean(ptp < FLAT_UV),
            "large_win_%": 100 * np.mean(ptp > LARGE_UV),
            "clipped_%": 100 * np.mean(clipped),
            "line50_ratio": line / eeg if eeg > 0 else np.nan,
        })
    q = pd.DataFrame(rows)

    # Robust z-score of log(std): compares each channel with the other 18
    s = np.log(q["std_uV"].to_numpy() + 1e-12)
    mad = np.median(np.abs(s - np.median(s)))
    q["robust_z"] = 0.6745 * (s - np.median(s)) / mad if mad > 0 else 0.0
    q["suspect"] = ((q["bad_samples_%"] > 0) | (q["flat_win_%"] > 20)
                    | (q["large_win_%"] > 20) | (q["clipped_%"] > 1)
                    | (q["robust_z"].abs() > 3.5))
    return q


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cohort = load_cohort()
    print("Main cohort:", cohort["group"].value_counts().to_dict())
    age_check(cohort)

    path = cohort["path"].iloc[EXAMPLE]
    edf_type, header = edf_header(path)
    data_uv, fs, total_s = read_segment(path)
    print(f"\n=== Example recording #{EXAMPLE} ({cohort['group'].iloc[EXAMPLE]}) ===")
    print(f"EDF type: {edf_type}")
    print(f"Sampling frequency: {fs:g} Hz (Nyquist {fs / 2:g} Hz)")
    print(f"Total duration: {total_s:.0f} s")
    print(f"Segment read: {data_uv.shape[0]} channels x {data_uv.shape[1]} samples "
          f"= {data_uv.nbytes / 1e6:.1f} MB")

    q = quality_table(data_uv, fs, header)
    print("\n=== Channel quality ===")
    print(q.round(2).to_string(index=False))
    print("\nSuspect channels:", q.loc[q["suspect"], "channel"].tolist() or "none")
    q.to_csv(OUT / "phase2_quality_example.csv", index=False)
    print(f"Saved tables in {OUT}")


if __name__ == "__main__":
    main()
