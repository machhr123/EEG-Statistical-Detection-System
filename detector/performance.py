"""
Phase 10: evaluate the FROZEN detectors on the TEST patients.
Run only when phase 9 is final. Do not change anything after seeing this.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import auc, dr, load_features, pr
from likelihood_ratio import NAMES, score


def wilson(k, n, z=1.96):
    """95% confidence interval for a proportion."""
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def bootstrap_auc(h0, h1, repeats=2000, seed=1):
    rng = np.random.default_rng(seed)
    values = [auc(rng.choice(h0, h0.size), rng.choice(h1, h1.size))
              for _ in range(repeats)]
    return np.percentile(values, [2.5, 97.5])


def metrics(y, decision):
    tp = int(np.sum(decision & y))
    fp = int(np.sum(decision & ~y))
    fn = int(np.sum(~decision & y))
    tn = int(np.sum(~decision & ~y))
    pd_, pfa = tp / (tp + fn), fp / (fp + tn)
    precision = tp / (tp + fp) if tp + fp else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn)
    return {"TP": tp, "FP": fp, "TN": tn, "FN": fn,
            "Pd_sensitivity": pd_, "Pd_low": wilson(tp, tp + fn)[0],
            "Pd_high": wilson(tp, tp + fn)[1],
            "Pfa": pfa, "Pfa_low": wilson(fp, fp + tn)[0],
            "Pfa_high": wilson(fp, fp + tn)[1],
            "Pm": 1 - pd_, "specificity": 1 - pfa,
            "precision": precision, "F1": f1}


def roc(s, y):
    gammas = np.r_[np.inf, np.sort(np.unique(s))[::-1], -np.inf]
    return ([np.mean(s[~y] > g) for g in gammas],
            [np.mean(s[y] > g) for g in gammas])


def main():
    pr.GRAPHS.mkdir(parents=True, exist_ok=True)
    model = json.loads((dr.OUT / "phase9_model.json").read_text())
    table = load_features()
    test = table[table["set"] == "test"]
    y = (test["group"] == "epileptic").to_numpy()

    rows, aucs = [], []
    plt.figure(figsize=(7, 7))
    for name in NAMES:
        s = score(test, model, name)
        low, high = bootstrap_auc(s[~y], s[y])
        aucs.append({"detector": name, "AUC": auc(s[~y], s[y]),
                     "low": low, "high": high})
        for rule, gamma in model["thresholds"][name].items():
            rows.append({"detector": name, "threshold_rule": rule,
                         "gamma": gamma, **metrics(y, s > gamma)})
        x, d = roc(s, y)
        width = 3 if name == model["primary"] else 1
        plt.plot(x, d, linewidth=width, label=f"{name} (AUC {aucs[-1]['AUC']:.2f})")
    plt.plot([0, 1], [0, 1], "k:")
    plt.xlabel("Pfa")
    plt.ylabel("Pd")
    plt.title("ROC on test patients")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(pr.GRAPHS / "phase10_roc.png", dpi=200)

    result, aucs = pd.DataFrame(rows), pd.DataFrame(aucs)
    result.to_csv(dr.OUT / "phase10_metrics.csv", index=False)
    aucs.to_csv(dr.OUT / "phase10_auc.csv", index=False)

    primary = model["primary"]
    chosen = result[(result["detector"] == primary)
                    & (result["threshold_rule"] == "neyman_pearson")].iloc[0]
    matrix = np.array([[chosen["TN"], chosen["FP"]], [chosen["FN"], chosen["TP"]]], int)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(matrix, cmap="Blues")
    for (i, j), v in np.ndenumerate(matrix):
        axes[0].text(j, i, str(v), ha="center", va="center", fontsize=18,
                     color="white" if v > matrix.max() / 2 else "black")
    axes[0].set_xticks([0, 1], ["decide H0", "decide H1"])
    axes[0].set_yticks([0, 1], ["true H0", "true H1"])
    axes[0].set_title(f"{primary}, Neyman-Pearson threshold")
    part = result[result["detector"] == primary]
    position = np.arange(len(part))
    axes[1].bar(position - 0.2, part["Pd_sensitivity"], 0.4, label="Pd")
    axes[1].bar(position + 0.2, part["Pfa"], 0.4, label="Pfa")
    axes[1].set_xticks(position, part["threshold_rule"])
    axes[1].set_ylim(0, 1)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(pr.GRAPHS / "phase10_performance.png", dpi=200)

    print(f"Test patients: healthy {np.sum(~y)}, epileptic {np.sum(y)}")
    print("Primary detector (chosen on validation):", primary)
    print("\n=== AUC with 95% bootstrap CI ===")
    print(aucs.round(3).to_string(index=False))
    print("\n=== Metrics ===")
    show = ["detector", "threshold_rule", "TP", "FP", "TN", "FN",
            "Pd_sensitivity", "Pfa", "precision", "F1"]
    print(result[show].round(3).to_string(index=False))
    plt.show()


if __name__ == "__main__":
    main()

