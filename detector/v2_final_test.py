"""
Phase 11C: ONE final look at the test patients for the frozen v2 detector.
RUN THIS FILE ONLY ONCE. Config was chosen by CV on develop+validate (v2_experiment.py):
wavelet features, pooled covariance, 4 features, Neyman-Pearson Pfa = 0.10.
The threshold comes from out-of-fold healthy scores of develop+validate, not from test.
The test set was already used once for v1 (C3), so it is now used twice: say so in the report.
"""
import numpy as np
import pandas as pd

from common import auc, dr, load_features
import v2_experiment as v2

PFA = 0.10
BOOT = 2000


def main():
    out_file = dr.OUT / "phase11_final_test.csv"
    if out_file.exists():
        raise SystemExit(f"{out_file} exists: the test set was already evaluated. Not running again.")
    table = load_features().merge(pd.read_csv(dr.OUT / "phase11_patient_wavelet.csv"),
                                  on="patient", how="left")
    wav = [c for c in table.columns if c.startswith("wav_")]
    train = table[table["set"].isin(["develop", "validate"])].reset_index(drop=True)
    test = table[table["set"] == "test"].reset_index(drop=True)

    # threshold from out-of-fold healthy scores (no test data involved)
    y, oof, _ = v2.cross_validate(train, wav, "pooled", 4)
    gamma = float(np.quantile(oof[:, ~y].ravel(), 1 - PFA))

    model = v2.fit(train, wav, "pooled", 4)
    s = v2.score(model, test)
    yt = (test["group"] == "epileptic").to_numpy()
    decide = s > gamma
    tp, fn = int(decide[yt].sum()), int((~decide[yt]).sum())
    fp, tn = int(decide[~yt].sum()), int((~decide[~yt]).sum())
    a = auc(s[~yt], s[yt])
    rng = np.random.default_rng(v2.SEED)
    boot = []
    for _ in range(BOOT):
        i = rng.integers(0, yt.size, yt.size)
        if yt[i].all() or (~yt[i]).all():
            continue
        boot.append(auc(s[i][~yt[i]], s[i][yt[i]]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    row = {"features": ";".join(model["features"]), "gamma": round(gamma, 4), "AUC": round(a, 3),
           "AUC_low": round(lo, 3), "AUC_high": round(hi, 3), "TP": tp, "FP": fp, "TN": tn, "FN": fn,
           "Pd": round(tp / (tp + fn), 3), "Pfa": round(fp / (fp + tn), 3),
           "precision": round(tp / (tp + fp), 3) if tp + fp else np.nan,
           "accuracy": round((tp + tn) / yt.size, 3)}
    pd.DataFrame([row]).to_csv(out_file, index=False)
    print("Frozen features:", model["features"])
    print(f"Threshold gamma = {gamma:.4f} (from CV healthy scores, Pfa target {PFA})")
    for k, v in row.items():
        if k not in ("features", "gamma"):
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
