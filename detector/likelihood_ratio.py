"""
Phase 9: build the detectors. RUN THIS FILE.
Parameters are estimated on DEVELOP, thresholds are chosen on VALIDATE.
TEST patients are not touched here.
"""
import json

import numpy as np
import pandas as pd
from scipy import stats

from common import auc, dr, load_features
from threshold_detector import (fit_preparation, matrix, np_threshold,
                                youden_threshold)

SHRINK = 0.1        # pulls covariance towards diagonal, steadier for small n
PFA_TARGET = 0.10


def estimate(x):
    """Mean and shrunk covariance of a Gaussian class model."""
    mean = x.mean(axis=0)
    cov = np.atleast_2d(np.cov(x, rowvar=False, ddof=1))
    cov = (1 - SHRINK) * cov + SHRINK * np.diag(np.diag(cov))
    return {"mean": mean.tolist(), "cov": cov.tolist()}


def log_pdf(x, model, columns, independent):
    mean = np.array(model["mean"])[columns]
    cov = np.array(model["cov"])[np.ix_(columns, columns)]
    if independent:
        cov = np.diag(np.diag(cov))
    return np.atleast_1d(stats.multivariate_normal(mean, cov).logpdf(x[:, columns]))


def score(table, model, name):
    """Test statistic T of detector `name` for every row of table."""
    if name == "age_only_baseline":
        return model["age_sign"] * table["age"].fillna(model["age_fill"]).to_numpy()
    x = matrix(table, model["preparation"])
    everything = list(range(x.shape[1]))
    h0, h1 = model["h0"], model["h1"]
    if name == "A_single_threshold":
        return model["sign"] * x[:, 0]
    if name == "B_gaussian_H0_test":            # distance from the healthy model
        d = x - np.array(h0["mean"])
        return np.einsum("ij,jk,ik->i", d, np.linalg.inv(h0["cov"]), d)
    columns = [0] if name == "C1_LRT_one_feature" else everything
    independent = name == "C2_LRT_independent"
    # log likelihood ratio: ln p(x|H1) - ln p(x|H0)
    return (log_pdf(x, h1, columns, independent)
            - log_pdf(x, h0, columns, independent))


NAMES = ["A_single_threshold", "B_gaussian_H0_test", "C1_LRT_one_feature",
         "C2_LRT_independent", "C3_LRT_joint", "age_only_baseline"]


def main():
    table = load_features()
    develop = table[table["set"] == "develop"]
    validate = table[table["set"] == "validate"]
    y_dev = (develop["group"] == "epileptic").to_numpy()
    y_val = (validate["group"] == "epileptic").to_numpy()

    preparation = fit_preparation(develop)
    x = matrix(develop, preparation)
    ages = develop["age"]
    model = {
        "preparation": preparation,
        "h0": estimate(x[~y_dev]), "h1": estimate(x[y_dev]),
        "sign": 1.0 if x[y_dev, 0].mean() > x[~y_dev, 0].mean() else -1.0,
        "age_sign": 1.0 if ages[y_dev].mean() > ages[~y_dev].mean() else -1.0,
        "age_fill": float(ages.median()),
        "thresholds": {},
    }
    prior1 = y_dev.mean()
    rows = []
    for name in NAMES:
        s = score(validate, model, name)
        gammas = {"neyman_pearson": np_threshold(s[~y_val], PFA_TARGET),
                  "youden": youden_threshold(s[~y_val], s[y_val])}
        if name.startswith("C"):
            # Bayes, equal error costs: ln gamma = ln(P(H0) / P(H1))
            gammas["bayes"] = float(np.log((1 - prior1) / prior1))
        if name == "B_gaussian_H0_test":
            # theoretical threshold if healthy features really were Gaussian
            gammas["chi_square_theory"] = float(
                stats.chi2.ppf(1 - PFA_TARGET, df=x.shape[1]))
        model["thresholds"][name] = gammas
        rows.append({"detector": name,
                     "auc_develop": auc(score(develop, model, name)[~y_dev],
                                        score(develop, model, name)[y_dev]),
                     "auc_validate": auc(s[~y_val], s[y_val])})
    result = pd.DataFrame(rows)
    # primary detector = best validation AUC (the age baseline cannot win)
    candidates = result[result["detector"] != "age_only_baseline"]
    model["primary"] = candidates.loc[candidates["auc_validate"].idxmax(), "detector"]

    (dr.OUT / "phase9_model.json").write_text(json.dumps(model, indent=2))
    result.to_csv(dr.OUT / "phase9_auc.csv", index=False)

    print("Selected features (log used?):", preparation["log"])
    print("\nH0 mean:", np.round(model["h0"]["mean"], 4))
    print("H1 mean:", np.round(model["h1"]["mean"], 4))
    print("\n", result.round(3).to_string(index=False))
    print("\nPrimary detector:", model["primary"])
    print("\nThresholds:")
    for name, g in model["thresholds"].items():
        print(f"  {name}: " + ", ".join(f"{k}={v:.3f}" for k, v in g.items()))

    print("\nBayes threshold for ln(Lambda) under other priors and costs:")
    for p1 in (0.01, 0.1, prior1, 0.5):
        for miss_cost in (1, 5):
            print(f"  P(H1)={p1:.2f}, cost(miss)/cost(false alarm)={miss_cost}: "
                  f"ln gamma = {np.log((1 - p1) / (p1 * miss_cost)):.2f}")


if __name__ == "__main__":
    main()
