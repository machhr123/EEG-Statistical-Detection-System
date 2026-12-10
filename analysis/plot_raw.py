"""
Phase 3: plot raw EEG of one healthy and one epileptic-category recording.
Needs data_reader.py in the same folder. Press Run in VS Code.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import data_reader as dr

GRAPHS = Path("results/graphs")
MIN_AGE = 16
PICK = {"healthy": 0, "epileptic": 0}   # change numbers to see other recordings
START_S = 30       # seconds after the start of the segment that was read
LENGTH_S = 10      # length shown


def adult_cohort():
    cohort = dr.load_cohort()
    born = pd.to_datetime(cohort["dob"], format="%d-%b-%Y", errors="coerce")
    recorded = pd.to_datetime(cohort["rec_date"], format="%d.%m.%y", errors="coerce")
    age = (recorded - born).dt.days / 365.25
    return cohort[age >= MIN_AGE].reset_index(drop=True)


def get_piece(cohort, group):
    path = cohort[cohort["group"] == group]["path"].iloc[PICK[group]]
    data, fs, _ = dr.read_segment(path)
    a = int(START_S * fs)
    piece = data[:, a: a + int(LENGTH_S * fs)]
    if piece.shape[1] == 0:
        raise ValueError("Recording too short: lower START_S or change PICK")
    # For display only: remove each channel's constant offset
    return piece - np.median(piece, axis=1, keepdims=True), fs


def draw(ax, piece, fs, spacing, title):
    t = START_S + np.arange(piece.shape[1]) / fs
    offsets = spacing * np.arange(len(dr.CHANNELS))[::-1]   # Fp1 on top
    for trace, off in zip(piece, offsets):
        ax.plot(t, trace + off, color="black", linewidth=0.6)
    ax.set_yticks(offsets, dr.CHANNELS)
    ax.set_xlabel("Time in segment (s)")
    ax.set_title(title)
    # vertical scale bar
    x = t[-1] + 0.2
    ax.plot([x, x], [0, spacing], color="red", linewidth=2)
    ax.text(x + 0.1, spacing / 2, f"{spacing:.0f} µV", color="red",
            rotation=90, va="center")


def main():
    GRAPHS.mkdir(parents=True, exist_ok=True)
    cohort = adult_cohort()
    print(f"Cohort with age >= {MIN_AGE}:", cohort["group"].value_counts().to_dict())

    pieces = {g: get_piece(cohort, g) for g in ("healthy", "epileptic")}
    # Same vertical scale in both panels, otherwise the comparison is unfair
    typical = np.median([np.percentile(np.abs(p), 95) for p, _ in pieces.values()])
    spacing = max(50.0, 50.0 * np.ceil(3 * typical / 50.0))

    fig, axes = plt.subplots(1, 2, figsize=(15, 9), sharey=True)
    for ax, (group, (piece, fs)) in zip(axes, pieces.items()):
        draw(ax, piece, fs, spacing, f"Raw EEG: {group} category ({fs:g} Hz)")
        print(f"{group}: std per channel (median) = "
              f"{np.median(piece.std(axis=1)):.1f} µV in this {LENGTH_S} s")
    fig.suptitle("Unfiltered EEG, one recording per category (offset removed for display)")
    fig.tight_layout()
    fig.savefig(GRAPHS / "phase3_raw_comparison.png", dpi=200)
    print(f"Saved: {GRAPHS / 'phase3_raw_comparison.png'}")
    plt.show()


if __name__ == "__main__":
    main()
