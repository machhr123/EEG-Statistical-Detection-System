"""
Phase 11A: wavelet, Teager-Kaiser and region-wise features.
Run after nonlinear_features.py. Press Run. Finished patients are skipped.
Needs: pip install PyWavelets
Output: results/tables/phase11_patient_wavelet.csv (one row per patient).
Column names start with wav_ so they are NOT mixed into the old feature set.
"""
import numpy as np
import pandas as pd
import pywt

import data_reader as dr
import plot_raw as pr
import preprocessing as pp
import signal_statistics as ss

CACHE = dr.OUT / "wavelet"
N = pp.WINDOW_S * pp.FS            # 250 samples per window
WAVELET, LEVEL = "db4", 4          # 4 is the deepest level a 250-sample window allows
# Level -> band at 125 Hz: A4 0-3.9 (delta), D4 3.9-7.8 (theta), D3 7.8-15.6 (alpha),
# D2 15.6-31 (beta), D1 31-62 (gamma + noise; the filter keeps only up to 45 Hz)
SUBBANDS = ["A4", "D4", "D3", "D2", "D1"]
REGIONS = {
    "frontal": ["Fp1", "Fp2", "F3", "F4", "F7", "F8", "Fz"],
    "temporal": ["T3", "T4", "T5", "T6"],
    "central": ["C3", "C4", "Cz"],
    "parietal": ["P3", "P4", "Pz"],
    "occipital": ["O1", "O2"],
}
REGIONAL = ["wavelet_entropy", "teager_mean", "rel_energy_D4", "rel_energy_D3"]


def window_features(x):
    """x: channels x windows x samples -> dict of channels x windows arrays."""
    coeffs = pywt.wavedec(x, WAVELET, level=LEVEL, axis=-1)      # [A4, D4, D3, D2, D1]
    energy = np.stack([np.sum(c ** 2, axis=-1) for c in coeffs], axis=-1)
    relative = energy / energy.sum(axis=-1, keepdims=True)
    entropy = -np.sum(relative * np.log(relative + 1e-12), axis=-1) / np.log(len(SUBBANDS))
    teager = np.mean(x[..., 1:-1] ** 2 - x[..., :-2] * x[..., 2:], axis=-1)
    out = {"wavelet_entropy": entropy, "teager_mean": teager}
    for i, name in enumerate(SUBBANDS):
        out[f"rel_energy_{name}"] = relative[..., i]
    return out


def process_patient(path, good_index):
    result = pp.preprocess(path)
    bad = result["bad"]
    names = [c for c, b in zip(dr.CHANNELS, bad) if not b]
    count = result["good_windows"].size
    x = result["clean"][~bad][:, : count * N].reshape(len(names), count, N)[:, good_index]
    per_channel = {k: np.median(v, axis=1) for k, v in window_features(x).items()}
    row = {}
    for k, v in per_channel.items():
        row[f"wav_{k}"] = float(np.median(v))
    for region, members in REGIONS.items():
        index = [i for i, n in enumerate(names) if n in members]
        for k in REGIONAL:
            row[f"wav_{region}_{k}"] = float(np.median(per_channel[k][index])) if index else np.nan
    return pd.DataFrame([row])


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    split = pd.read_csv(dr.OUT / "split.csv")
    cohort = pr.adult_cohort()
    paths = {"P" + str(s)[:10]: p for s, p in zip(cohort["sha256"], cohort["path"])}
    rows = []
    for i, row in enumerate(split.itertuples(), 1):
        file = CACHE / f"{row.patient}.csv"
        if not file.exists():
            windows = pd.read_csv(ss.CACHE / f"{row.patient}.csv.gz",
                                  usecols=["window"])["window"].unique()
            process_patient(paths[row.patient], np.sort(windows)).to_csv(
                file, index=False, float_format="%.6g")
        table = pd.read_csv(file)
        table.insert(0, "patient", row.patient)
        rows.append(table)
        print(f"  {i}/{len(split)} done", end="\r")
    everything = pd.concat(rows, ignore_index=True)
    everything.to_csv(dr.OUT / "phase11_patient_wavelet.csv", index=False)
    print("\n\nSaved:", dr.OUT / "phase11_patient_wavelet.csv", everything.shape)
    print("Missing values:", int(everything.isna().sum().sum()))
    print(everything.describe().loc[["min", "50%", "max"]].T.round(4).to_string())


if __name__ == "__main__":
    main()
