"""
Step 2: label bias and positive-unlabeled (PU) correction for undiagnosed CKD.

Input : data/cohort.parquet (or .csv) from 01_build_cohort.py
Output: results/step2_results.json, results/step2_main.csv, results/step2_subgroups.csv,
        results/step2_audit_curve.csv

Question each model answers, all evaluated on the TEMPORAL TEST period against
laboratory-defined CKD (the truth):

  diagnosis   trained on self-reported diagnosis (what EHR-style labels give you)
  pu_scar     Elkan-Noto PU correction (assumes diagnosis is random among the sick;
              note: a monotone rescaling, so it cannot change ranking / AUROC)
  pu_sar      PU correction with a diagnosis-propensity model e(x) learned from a small
              lab-verified "audit" subsample of the development data (SAR assumption)
  pu_twopart  P(y|x) = P(s=1|x) * P(y=1|s=1) + P(s=0|x) * P(y=1|s=0,x): diagnosis model on all
              development data, plus a "hidden-case" model learned on undiagnosed audit members
  audit_only  supervised model trained only on that same audit subsample (honest
              baseline: does PU beat just using the audit labels?)
  oracle      trained on lab-defined CKD in all development data (upper bound)

Screening features never include kidney labs (creatinine, ACR, BUN, cystatin C).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

SEED = 2026
SCREEN_FRACTION = 0.20          # flag the top 20% highest-risk people
AUDIT_FRACTIONS = [0.05, 0.10, 0.25, 0.50]
AUDIT_REPS = 20
N_BOOT = 500
E_MIN = 0.02                    # floor for the diagnosis propensity

NUMERIC = ["age", "female", "income_pir", "education", "bmi", "waist", "sbp", "dbp",
           "told_htn", "htn_meds", "told_high_chol", "told_diabetes", "chf", "chd",
           "heart_attack", "stroke", "ever_smoker", "insured", "self_rated_health",
           "healthcare_visits"]
RACES = ["NH Black", "Mexican American", "Other Hispanic", "Other/Multi"]  # ref: NH White
LAB_COLUMNS = {"scr", "egfr", "acr", "ckd_stage_egfr"}


# --------------------------------------------------------------------------
# Data and preprocessing
# --------------------------------------------------------------------------
def load(path: Path) -> pd.DataFrame:
    if path.with_suffix(".parquet").exists():
        return pd.read_parquet(path.with_suffix(".parquet"))
    return pd.read_csv(path.with_suffix(".csv"))


def make_features(d: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=d.index)
    for c in NUMERIC:
        X[c] = pd.to_numeric(d[c], errors="coerce") if c in d.columns else np.nan
    X.loc[X["education"] > 5, "education"] = np.nan          # 7/9 = refused / don't know
    X["age"] = X["age"].clip(upper=80)                         # top-coded at 85 before 2007, 80 after
    X.loc[X["told_htn"] == 0, "htn_meds"] = 0                  # only asked if told HTN
    for r in RACES:
        X[f"race_{r}"] = (d["race_eth"] == r).astype(float)
    assert not (LAB_COLUMNS & set(X.columns)), "kidney labs must not be features"
    return X


class Prep:
    """Median imputation + missing indicators + standardisation, fitted on development only."""

    def fit(self, X: pd.DataFrame) -> "Prep":
        self.cols = [c for c in X.columns if X[c].notna().any()]
        self.med = X[self.cols].median()
        self.ind = [c for c in self.cols if X[c].isna().mean() > 0.01]
        Z = self._raw(X)
        self.mu, self.sd = Z.mean(), Z.std().replace(0, 1)
        return self

    def _raw(self, X: pd.DataFrame) -> pd.DataFrame:
        Z = X[self.cols].fillna(self.med)
        for c in self.ind:
            Z[f"{c}_missing"] = X[c].isna().astype(float)
        return Z

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return ((self._raw(X) - self.mu) / self.sd).to_numpy()


def logreg() -> LogisticRegression:
    return LogisticRegression(C=1.0, max_iter=2000)


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
def fit_predict(X, y, Xt):
    m = logreg().fit(X, y)
    return m.predict_proba(Xt)[:, 1]


def elkan_noto_c(X, s, rng) -> float:
    """c = P(diagnosed | sick), estimated out-of-fold as mean g(x) over labelled positives."""
    oof = np.zeros(len(s))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=rng.integers(1e9)).split(X, s):
        oof[va] = logreg().fit(X[tr], s[tr]).predict_proba(X[va])[:, 1]
    return float(oof[s == 1].mean())


def pu_sar(X, s, y, audit_idx, Xt):
    """P(y=1|x) = P(s=1|x) / e(x), with e(x) = P(s=1|y=1,x) learned on audited positives."""
    g = fit_predict(X, s, Xt)
    pos = audit_idx[y[audit_idx] == 1]
    if len(np.unique(s[pos])) < 2:
        e = np.full(len(Xt), max(s[pos].mean(), E_MIN))
    else:
        e = fit_predict(X[pos], s[pos], Xt)
    return np.clip(g / np.maximum(e, E_MIN), 0, 1)


def pu_twopart(X, s, y, audit_idx, Xt):
    """Diagnosed part from all data; hidden part learned on audited, undiagnosed people."""
    gs = fit_predict(X, s, Xt)
    a1, a0 = audit_idx[s[audit_idx] == 1], audit_idx[s[audit_idx] == 0]
    q = y[a1].mean() if len(a1) else 1.0                       # P(lab CKD | diagnosed)
    if y[a0].sum() >= 5 and (1 - y[a0]).sum() >= 5:
        h = fit_predict(X[a0], y[a0], Xt)                      # P(lab CKD | undiagnosed, x)
    else:
        h = np.full(len(Xt), y[a0].mean() if len(a0) else 0.0)
    return np.clip(gs * q + (1 - gs) * h, 0, 1)


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def calib(y, p):
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    m = LogisticRegression(C=1e6, max_iter=2000).fit(lp.reshape(-1, 1), y)
    return float(m.intercept_[0]), float(m.coef_[0, 0])


def metrics(y, p, hidden, frac=SCREEN_FRACTION) -> dict:
    flag = p >= np.quantile(p, 1 - frac)
    out = {
        "auroc": roc_auc_score(y, p),
        "auprc": average_precision_score(y, p),
        "brier": brier_score_loss(y, p),
        "o_to_e": y.mean() / p.mean(),
        "sens_top20": flag[y == 1].mean(),
        "hidden_capture_top20": flag[hidden == 1].mean() if hidden.sum() else np.nan,
    }
    out["cal_intercept"], out["cal_slope"] = calib(y, p)
    return out


def bootstrap_ci(y, p, hidden, rng, n=N_BOOT) -> dict:
    keys, boots = None, []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        m = metrics(y[i], p[i], hidden[i])
        keys = keys or list(m)
        boots.append([m[k] for k in keys])
    b = np.array(boots)
    return {k: (float(np.nanpercentile(b[:, j], 2.5)), float(np.nanpercentile(b[:, j], 97.5)))
            for j, k in enumerate(keys)}


SUBGROUPS = {
    "race": lambda d: d["race_eth"],
    "insured": lambda d: d["insured"].map({1.0: "insured", 0.0: "uninsured"}),
    "income": lambda d: np.where(d["income_pir"] < 1.3, "low (<1.3 PIR)",
                                 np.where(d["income_pir"].notna(), "higher", None)),
    "age": lambda d: np.where(d["age"] < 60, "<60", ">=60"),
    "sex": lambda d: d["female"].map({1: "female", 0: "male"}),
}


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def run(d: pd.DataFrame, outdir: Path) -> dict:
    rng = np.random.default_rng(SEED)
    outdir.mkdir(parents=True, exist_ok=True)
    dev, test = d[d["period"] == "development"], d[d["period"] == "temporal_test"]
    prep = Prep().fit(make_features(dev))
    X, Xt = prep.transform(make_features(dev)), prep.transform(make_features(test))
    s, y = dev["ckd_aware"].to_numpy(int), dev["ckd_true"].to_numpy(int)
    yt, ht = test["ckd_true"].to_numpy(int), test["ckd_hidden"].to_numpy(int)

    # who is hidden? descriptive label-bias numbers
    desc = {
        "n_dev": len(dev), "n_test": len(test),
        "ckd_dev": int(y.sum()), "ckd_test": int(yt.sum()),
        "aware_among_ckd_dev": float(s[y == 1].mean()),
        "aware_among_ckd_test": float(test.loc[test.ckd_true == 1, "ckd_aware"].mean()),
        "aware_without_lab_ckd_dev": int(((s == 1) & (y == 0)).sum()),
    }

    preds = {}
    preds["diagnosis"] = fit_predict(X, s, Xt)
    c = elkan_noto_c(X, s, rng)
    preds["pu_scar"] = np.clip(preds["diagnosis"] / c, 0, 1)
    preds["oracle"] = fit_predict(X, y, Xt)
    desc["elkan_noto_c"] = c

    # audit subsample: one representative draw at 10% for the main table
    audit = rng.choice(len(dev), int(0.10 * len(dev)), replace=False)
    preds["pu_sar_10pct"] = pu_sar(X, s, y, audit, Xt)
    preds["pu_twopart_10pct"] = pu_twopart(X, s, y, audit, Xt)
    preds["audit_only_10pct"] = fit_predict(X[audit], y[audit], Xt)

    main, cis = {}, {}
    for name, p in preds.items():
        main[name] = metrics(yt, p, ht)
        cis[name] = bootstrap_ci(yt, p, ht, rng)
    main_df = pd.DataFrame(main).T.round(3)
    main_df.to_csv(outdir / "step2_main.csv")

    # audit-size curve, repeated draws
    curve = []
    for f in AUDIT_FRACTIONS:
        for r in range(AUDIT_REPS):
            a = rng.choice(len(dev), max(int(f * len(dev)), 20), replace=False)
            for name, p in [("pu_sar", pu_sar(X, s, y, a, Xt)),
                            ("pu_twopart", pu_twopart(X, s, y, a, Xt)),
                            ("audit_only", fit_predict(X[a], y[a], Xt))]:
                curve.append({"audit_fraction": f, "rep": r, "model": name, **metrics(yt, p, ht)})
    curve_df = (pd.DataFrame(curve).groupby(["audit_fraction", "model"])
                .agg(["mean", "std"]).drop(columns="rep").round(3))
    curve_df.to_csv(outdir / "step2_audit_curve.csv")

    # subgroups: AUROC and hidden-case capture (threshold from the whole test set)
    rows = []
    for gname, fn in SUBGROUPS.items():
        g = pd.Series(fn(test), index=test.index)
        for level in g.dropna().unique():
            m = (g == level).to_numpy()
            if yt[m].sum() < 10 or (1 - yt[m]).sum() < 10:
                continue
            for name, p in preds.items():
                thr = np.quantile(p, 1 - SCREEN_FRACTION)
                rows.append({"subgroup": gname, "level": level, "model": name,
                             "n": int(m.sum()), "n_ckd": int(yt[m].sum()),
                             "n_hidden": int(ht[m].sum()),
                             "hidden_share_of_ckd": ht[m].sum() / max(yt[m].sum(), 1),
                             "auroc": roc_auc_score(yt[m], p[m]),
                             "hidden_capture_top20": (p[m][ht[m] == 1] >= thr).mean()
                             if ht[m].sum() else np.nan})
    sub_df = pd.DataFrame(rows).round(3)
    sub_df.to_csv(outdir / "step2_subgroups.csv", index=False)

    res = {"descriptive": desc, "main": main, "ci95": cis}
    (outdir / "step2_results.json").write_text(json.dumps(res, indent=2, default=float))

    print("\nLabel bias, development period")
    for k, v in desc.items():
        print(f"  {k:28s} {v:.3f}" if isinstance(v, float) else f"  {k:28s} {v}")
    print("\nTemporal test, truth = lab-defined CKD")
    print(main_df[["auroc", "auprc", "cal_slope", "o_to_e", "sens_top20",
                   "hidden_capture_top20"]].to_string())
    print("\nAudit-size curve (mean over draws)")
    print(curve_df.xs("mean", axis=1, level=1)[["auroc", "hidden_capture_top20",
                                                 "o_to_e"]].to_string())
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default="data/cohort", type=Path)
    ap.add_argument("--out", default="results", type=Path)
    a = ap.parse_args()
    run(load(a.cohort), a.out)


if __name__ == "__main__":
    main()
