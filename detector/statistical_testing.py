"""
Phase 8: compare the two categories feature by feature. DEVELOP patients only.
One value per patient, so observations are independent. Press Run.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from common import auc, dr, feature_columns, load_features, pr


def benjamini_hochberg(p):
    """False discovery rate adjusted p-values."""
    p = np.asarray(p)
    order = np.argsort(p)
    ranked = p[order] * p.size / np.arange(1, p.size + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(p)
    out[order] = np.minimum(ranked, 1)
    return out


def compare(h, e):
    n0, n1 = h.size, e.size
    v0, v1 = h.var(ddof=1), e.var(ddof=1)
    difference = e.mean() - h.mean()
    se = np.sqrt(v0 / n0 + v1 / n1)
    freedom = se ** 4 / ((v0 / n0) ** 2 / (n0 - 1) + (v1 / n1) ** 2 / (n1 - 1))
    half = stats.t.ppf(0.975, freedom) * se
    pooled = np.sqrt(((n0 - 1) * v0 + (n1 - 1) * v1) / (n0 + n1 - 2))
    normal = min(stats.shapiro(h).pvalue, stats.shapiro(e).pvalue) > 0.05
    equal_var = stats.levene(h, e).pvalue > 0.05
    return {
        "median_healthy": np.median(h), "median_epileptic": np.median(e),
        "mean_difference": difference,
        "ci95_low": difference - half, "ci95_high": difference + half,
        "cohens_d": difference / pooled,
        "auc": auc(h, e),
        "normality_ok": normal,
        # Student's t only where its assumptions are not rejected
        "student_p": stats.ttest_ind(h, e).pvalue if normal and equal_var else np.nan,
        "welch_p": stats.ttest_ind(h, e, equal_var=False).pvalue,
        "mannwhitney_p": stats.mannwhitneyu(h, e).pvalue,
    }


def main():
    pr.GRAPHS.mkdir(parents=True, exist_ok=True)
    table = load_features()
    develop = table[table["set"] == "develop"]
    healthy = develop[develop["group"] == "healthy"]
    epileptic = develop[develop["group"] == "epileptic"]

    rows = []
    for f in feature_columns(table):
        h, e = healthy[f].dropna().to_numpy(), epileptic[f].dropna().to_numpy()
        if np.ptp(np.r_[h, e]) == 0:
            continue
        row = {"feature": f, **compare(h, e)}
        row["spearman_with_age"] = stats.spearmanr(develop[f], develop["age"],
                                                   nan_policy="omit").statistic
        rows.append(row)
    result = pd.DataFrame(rows)
    # Mann-Whitney is the primary test (it needs no Gaussian assumption)
    result["p_fdr"] = benjamini_hochberg(result["mannwhitney_p"])
    result["p_bonferroni"] = np.minimum(result["mannwhitney_p"] * len(result), 1)
    result["strength"] = (result["auc"] - 0.5).abs()
    result = result.sort_values("strength", ascending=False)
    result.to_csv(dr.OUT / "phase8_comparison.csv", index=False)

    print(f"Develop patients: healthy {len(healthy)}, epileptic {len(epileptic)}")
    print(f"Features tested: {len(result)}")
    print(f"Significant after FDR (q<0.05): {(result['p_fdr'] < 0.05).sum()}")
    print(f"Significant after Bonferroni: {(result['p_bonferroni'] < 0.05).sum()}")
    columns = ["feature", "auc", "cohens_d", "mannwhitney_p", "p_fdr",
               "spearman_with_age"]
    print("\n=== Top 15 ===")
    print(result[columns].head(15).round(4).to_string(index=False))
    print(f"\nAge alone: AUC = {auc(healthy['age'].dropna(), epileptic['age'].dropna()):.3f}")

    top = result["feature"].head(6).tolist()
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, f in zip(axes.ravel(), top):
        sns.boxplot(data=develop, x="group", y=f, ax=ax, order=["healthy", "epileptic"])
        ax.set_title(f, fontsize=9)
        ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(pr.GRAPHS / "phase8_top_features.png", dpi=200)

    names = result["feature"].head(15).tolist()
    plt.figure(figsize=(11, 9))
    sns.heatmap(develop[names].corr(method="spearman"), cmap="coolwarm",
                vmin=-1, vmax=1, annot=True, fmt=".1f", annot_kws={"size": 7})
    plt.title("Spearman correlation between the strongest features")
    plt.tight_layout()
    plt.savefig(pr.GRAPHS / "phase8_correlation.png", dpi=200)
    plt.show()


if __name__ == "__main__":
    main()
