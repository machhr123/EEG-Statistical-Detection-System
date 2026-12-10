"""
Phase 4: resample, band-pass, (notch only if needed), bad channels,
average reference, artifact-window marking.
Needs data_reader.py and plot_raw.py in the same folder. Press Run.
The raw signal is never overwritten; filtered data is a separate copy.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

import data_reader as dr
import plot_raw as pr

FS = 125                 # common sampling rate for every recording
LOW, HIGH = 0.5, 45.0    # pass band (Hz)
ORDER = 4
NOTCH_IF_RATIO = 0.10    # notch only if P(48-52) / P(1-45) exceeds this
WINDOW_S = 2
FLAT_UV = 1.0
ARTIFACT_UV = 500.0      # lenient on purpose: epileptic spikes can be large

SOS = signal.butter(ORDER, [LOW, HIGH], btype="bandpass", fs=FS, output="sos")


def to_common_rate(x, fs):
    """Polyphase resampling (it has a built-in anti-aliasing filter)."""
    if round(fs) == FS:
        return x.copy()
    return signal.resample_poly(x, FS, int(round(fs)), axis=1)


def line_ratio(x):
    f, p = signal.welch(x, fs=FS, nperseg=4 * FS, axis=1)
    line = p[:, (f >= 48) & (f <= 52)].sum(axis=1)
    eeg = p[:, (f >= 1) & (f <= 45)].sum(axis=1)
    return float(np.median(line / np.maximum(eeg, 1e-20)))


def bandpass(x):
    """Forward-backward filtering: zero phase, magnitude response |H(f)|^2."""
    return signal.sosfiltfilt(SOS, x, axis=1)


def find_bad_channels(x):
    """Flat channels, or channels whose log(std) is a robust outlier."""
    std = x.std(axis=1)
    flat = std < FLAT_UV
    s = np.log(std + 1e-12)
    med = np.median(s[~flat]) if np.any(~flat) else 0.0
    mad = np.median(np.abs(s[~flat] - med)) if np.any(~flat) else 0.0
    # require both: statistically unusual AND more than 3x away from the median
    odd = (0.6745 * np.abs(s - med) > 3.5 * mad) & (np.abs(s - med) > np.log(3))
    return flat | odd


def average_reference(x, bad):
    """y_i(t) = x_i(t) - mean over GOOD channels of x_j(t)."""
    return x - x[~bad].mean(axis=0, keepdims=True)


def good_windows(x, bad):
    """True for each 2 s window where no good channel is extreme or flat."""
    n = WINDOW_S * FS
    count = x.shape[1] // n
    w = x[~bad, : count * n].reshape(-1, count, n)
    ptp = np.ptp(w, axis=2)
    return np.all((ptp < ARTIFACT_UV) & (ptp > FLAT_UV), axis=0)


def preprocess(path):
    """Full chain for one recording. Later phases will call this."""
    data, fs, _ = dr.read_segment(path)
    raw = to_common_rate(data, fs)
    ratio = line_ratio(raw)
    x = raw
    if ratio > NOTCH_IF_RATIO:
        b, a = signal.iirnotch(50.0, Q=30, fs=FS)
        x = signal.filtfilt(b, a, x, axis=1)
    x = bandpass(x)
    bad = find_bad_channels(x)
    if (~bad).sum() < 10:
        raise ValueError("More than half of the channels are bad")
    clean = average_reference(x, bad)
    return {"raw": raw, "filtered": x, "clean": clean, "bad": bad,
            "good_windows": good_windows(clean, bad),
            "line_ratio": ratio, "notch": ratio > NOTCH_IF_RATIO}


def plot_response():
    f, h = signal.sosfreqz(SOS, worN=8192, fs=FS)
    gain_db = 20 * np.log10(np.maximum(np.abs(h) ** 2, 1e-6))   # filtfilt: |H|^2
    plt.figure(figsize=(9, 4))
    plt.plot(f, gain_db)
    for v in (LOW, HIGH, 50):
        plt.axvline(v, color="gray", linestyle="--", linewidth=0.8)
    plt.ylim(-80, 5)
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Gain (dB)")
    plt.title("Butterworth band-pass, order 4, applied forward and backward")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(pr.GRAPHS / "phase4_filter_response.png", dpi=200)
    print("Gain (dB): " + ", ".join(
        f"{v} Hz = {np.interp(v, f, gain_db):.1f}" for v in (0.5, 1, 10, 45, 50, 60)))


def plot_before_after(result):
    names = ["Fp1", "C3", "O1", "Pz"]
    a, b = 30 * FS, 40 * FS
    t = np.arange(a, b) / FS
    fig, axes = plt.subplots(len(names), 2, figsize=(15, 9))
    for row, name in zip(axes, names):
        i = dr.CHANNELS.index(name)
        raw, clean = result["raw"][i], result["clean"][i]
        row[0].plot(t, raw[a:b] - np.median(raw[a:b]), color="gray",
                    linewidth=0.7, label="raw")
        row[0].plot(t, clean[a:b], color="black", linewidth=0.7, label="processed")
        row[0].set_ylabel(f"{name} (µV)")
        for x, label, color in ((raw, "raw", "gray"), (clean, "processed", "black")):
            f, p = signal.welch(x, fs=FS, nperseg=4 * FS)
            row[1].semilogy(f, p, label=label, color=color, linewidth=0.9)
        row[1].set_ylabel("PSD (µV²/Hz)")
    axes[0, 0].legend()
    axes[0, 1].legend()
    axes[-1, 0].set_xlabel("Time (s)")
    axes[-1, 1].set_xlabel("Frequency (Hz)")
    fig.suptitle("Raw vs processed (band-pass + average reference)")
    fig.tight_layout()
    fig.savefig(pr.GRAPHS / "phase4_raw_vs_processed.png", dpi=200)


def main():
    pr.GRAPHS.mkdir(parents=True, exist_ok=True)
    cohort = pr.adult_cohort()
    plot_response()
    for group in ("healthy", "epileptic"):
        path = cohort[cohort["group"] == group]["path"].iloc[pr.PICK[group]]
        r = preprocess(path)
        g = r["good_windows"]
        bad = [c for c, flag in zip(dr.CHANNELS, r["bad"]) if flag]
        print(f"\n=== {group} example ===")
        print(f"50 Hz ratio: {r['line_ratio']:.4f}  notch applied: {r['notch']}")
        print(f"Bad channels: {bad or 'none'}")
        print(f"Good windows: {g.sum()} of {g.size} ({100 * g.mean():.1f}%)")
        print(f"Median channel std: raw {np.median(r['raw'].std(axis=1)):.1f} µV, "
              f"processed {np.median(r['clean'].std(axis=1)):.1f} µV")
        if group == "healthy":
            plot_before_after(r)
    print(f"\nGraphs saved in {pr.GRAPHS}")
    plt.show()


if __name__ == "__main__":
    main()
