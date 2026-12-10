"""
Phase 1: inspect manifest.csv and EDF headers. No signal processing here.

Run:  python phase1_inspect.py "D:\\path\\to\\iitmandieegs_max"
Optional: --verify-hash  (re-computes SHA-256 of all files; slow for 19 GB)

Privacy: the summary contains only counts and aggregates. Names, IDs, DOBs and
file names are never written to it.
"""
import argparse
import hashlib
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("results/tables")


def read_edf_header(path):
    """Parse the fixed-width ASCII EDF header (patient name field is skipped)."""
    with open(path, "rb") as f:
        main = f.read(256)
        header_bytes = int(main[184:192])
        reserved = main[192:236].decode("latin-1").strip()
        n_records = int(main[236:244])
        record_s = float(main[244:252])
        ns = int(main[252:256])
        block = f.read(ns * 256)

    pos = 0

    def field(width):
        nonlocal pos
        vals = [block[pos + i * width: pos + (i + 1) * width].decode("latin-1").strip()
                for i in range(ns)]
        pos += ns * width
        return vals

    labels = field(16)
    field(80)                      # transducer type
    units = field(8)
    pmin, pmax = field(8), field(8)
    dmin, dmax = field(8), field(8)
    prefilter = field(80)
    samples = [int(x) for x in field(8)]

    # A truncated file has fewer bytes than the header promises
    expected = header_bytes + max(n_records, 0) * sum(samples) * 2
    channels = []
    for i in range(ns):
        channels.append({
            "label": labels[i],
            "unit": units[i],
            "fs": samples[i] / record_s if record_s > 0 else np.nan,
            "phys_min": float(pmin[i]), "phys_max": float(pmax[i]),
            "dig_min": float(dmin[i]), "dig_max": float(dmax[i]),
            "prefilter": prefilter[i],
        })
    return {
        "format": reserved or "EDF",
        "duration_s": n_records * record_s,
        "size_ok": n_records > 0 and path.stat().st_size >= expected,
        "channels": channels,
    }


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def year_of(series):
    """Four-digit year from a date string, whatever the date layout."""
    return pd.to_numeric(series.astype(str).str.extract(r"((?:19|20)\d{2})")[0],
                         errors="coerce")


def file_name(value):
    return str(value).replace("\\", "/").split("/")[-1].lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path, nargs="?",
                    default=Path(r"C:\Users\kanoj\Downloads\EEG\iitmandieegs_max"))
    ap.add_argument("--verify-hash", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    report = []

    def say(title, obj=""):
        text = f"\n=== {title} ===\n{obj}"
        print(text)
        report.append(text)

    # ---------- manifest ----------
    m = pd.read_csv(args.root / "manifest.csv", dtype={"patient_id": str, "mrn_token": str})
    m = m.rename(columns={"sex_name_raw": "sex_name", "n_channels": "n_channel"})
    m["group"] = m["group"].astype(str).str.strip().str.lower()
    say("Rows / columns", f"{m.shape}\n{list(m.columns)}")
    say("Missing values per column", m.isna().sum().to_string())
    say("Recordings per group", m["group"].value_counts().to_string())
    say("UNIQUE PATIENTS per group (real sample size)",
        m.groupby("group")["patient_id"].nunique().to_string())
    per_patient = m.groupby(["group", "patient_id"]).size()
    say("Recordings per patient", per_patient.groupby("group").describe().round(2).to_string())

    # ---------- leakage checks ----------
    say("Leakage checks", "\n".join([
        f"patient_id present in >1 group: {(m.groupby('patient_id')['group'].nunique() > 1).sum()}",
        f"mrn_token linked to >1 patient_id: {(m.groupby('mrn_token')['patient_id'].nunique() > 1).sum()}",
        f"patient_id linked to >1 mrn_token: {(m.groupby('patient_id')['mrn_token'].nunique() > 1).sum()}",
        f"duplicate sha256 rows: {m['sha256'].dropna().duplicated().sum()}",
    ]))

    # ---------- confounders ----------
    say("Group x centre", pd.crosstab(m["group"], m["center"]).to_string())
    sex = m["sex_name"].astype(str).str.strip().str.lower().map(
        {"m": "M", "male": "M", "f": "F", "female": "F"}).fillna("other/unclear")
    say("Group x sex (raw text is never printed)", pd.crosstab(m["group"], sex).to_string())
    # Date layouts with every digit shown as 9 and every letter as A
    for col in ("dob", "rec_date"):
        shape = (m[col].fillna("missing").astype(str)
                 .str.replace(r"[A-Za-z]", "A", regex=True)
                 .str.replace(r"\d", "9", regex=True))
        say(f"{col} layout", shape.value_counts().head(5).to_string())
    say("Group x channel count", pd.crosstab(m["group"], m["n_channel"]).to_string())
    m["age"] = year_of(m["rec_date"]) - year_of(m["dob"])
    bad_age = m["age"].isna() | ~m["age"].between(0, 110)
    ages = m[~bad_age].groupby(["group", "patient_id"])["age"].median()
    say(f"Approx. age per patient (unusable rows: {bad_age.sum()})",
        ages.groupby("group").describe().round(1).to_string())
    say("Recording year per group",
        pd.crosstab(m["group"], year_of(m["rec_date"])).to_string())
    say("Duration (s) per group", m.groupby("group")["duration_s"].describe().round(1).to_string())

    # ---------- EDF headers ----------
    files = [p for g in ("epileptic", "healthy") for p in (args.root / g).rglob("*")
             if p.suffix.lower() == ".edf"]
    on_disk = {p.name.lower() for p in files}
    listed = set(m["dest"].map(file_name))
    say("Files vs manifest (matched by file name in 'dest')",
        f"on disk: {len(files)}\nlisted but missing: {len(listed - on_disk)}\n"
        f"on disk but not listed: {len(on_disk - listed)}\n"
        f"repeated names on disk: {len(files) - len(on_disk)}")

    rows, labels, units, prefilters = [], Counter(), Counter(), Counter()
    annotations = Counter()
    failed = Counter()
    keywords = r"seiz|\bsz\b|ictal|spike|sharp|epilep|jerk|convuls|discharge"
    flagged = Counter()
    try:
        import mne
    except ImportError:
        mne = None

    for i, path in enumerate(files, 1):
        group = path.relative_to(args.root).parts[0]
        try:
            h = read_edf_header(path)
        except Exception as e:
            failed[type(e).__name__] += 1
            continue
        signal = [c for c in h["channels"] if "annotation" not in c["label"].lower()]
        for c in signal:
            labels[c["label"]] += 1
            units[c["unit"]] += 1
            prefilters[c["prefilter"]] += 1
        names = [c["label"] for c in signal]
        system = ("A (-REF)" if any(n.endswith("-REF") for n in names) else
                  "B (-Ref)" if any(n.endswith("-Ref") for n in names) else "C (other)")
        rows.append({
            "system": system,
            "group": group,
            "format": h["format"],
            "n_signal": len(signal),
            "fs_set": "/".join(str(round(v, 2)) for v in sorted({c["fs"] for c in signal})),
            "duration_s": h["duration_s"],
            "size_ok": h["size_ok"],
        })
        if mne is not None:
            try:
                texts = [str(d) for d in mne.read_annotations(path).description]
                for d in texts:
                    annotations[(group, d)] += 1
                if any(re.search(keywords, d, re.I) for d in texts):
                    flagged[group] += 1
            except Exception:
                failed[f"annotation_read ({group})"] += 1
        if i % 25 == 0:
            print(f"  headers read: {i}/{len(files)}")

    h = pd.DataFrame(rows)
    say("Unreadable items", dict(failed) or "none")
    if mne is None:
        say("WARNING", "mne not installed, so annotations were NOT checked")
    if len(h):
        say("Recording system x group", pd.crosstab(h["group"], h["system"]).to_string())
        say("EDF format", pd.crosstab(h["group"], h["format"]).to_string())
        say("Sampling frequencies (Hz)", pd.crosstab(h["group"], h["fs_set"]).to_string())
        say("Signal channels per file", pd.crosstab(h["group"], h["n_signal"]).to_string())
        say("Header duration (s)", h.groupby("group")["duration_s"].describe().round(1).to_string())
        say("Truncated / invalid files", int((~h["size_ok"]).sum()))
        say("Channel labels (label: number of files)", dict(labels.most_common()))
        say("Physical units", dict(units))
        say("Header prefilter strings", dict(prefilters.most_common(15)))

    # Annotation text is free text and may contain names, so keep it in its own file
    say("Annotations found", f"total: {sum(annotations.values())}, distinct: {len(annotations)}")
    pd.DataFrame([(g, d, n) for (g, d), n in annotations.most_common()],
                 columns=["group", "text", "count"]).to_csv(
        OUT / "annotations_PRIVATE.csv", index=False)

    say("Recordings with seizure/spike-like words in annotations", dict(flagged) or "none")

    if args.verify_hash:
        expected = {file_name(d): str(s).lower() for d, s in zip(m["dest"], m["sha256"])}
        bad = sum(sha256_of(p) != expected.get(p.name.lower()) for p in files)
        say("SHA-256 mismatches or unlisted", bad)

    (OUT / "phase1_summary.txt").write_text("\n".join(report), encoding="utf-8")
    print(f"\nSaved: {OUT / 'phase1_summary.txt'}")


if __name__ == "__main__":
    main()
