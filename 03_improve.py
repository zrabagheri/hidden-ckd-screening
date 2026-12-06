"""
Step 3: a stronger model and a fairer screening rule.

Screening is for people who do NOT already know they have CKD, so everything here
is evaluated among undiagnosed people in the temporal-test period, with
laboratory-defined CKD as the truth (i.e. we look for hidden cases).

Compared:
  model family : logistic regression (LR) vs histogram gradient boosting (GB)
  training     : diagnosis label (all dev) | lab label, all dev (oracle)
                 | lab label, undiagnosed dev only ("target the hidden")
                 | lab label, 10% audit of dev (10 separate draws; metrics averaged)
  screening    : global top 20%  vs  age-stratified top 20% (same total budget)

Outputs: results/step3_main.csv, results/step3_subgroups.csv
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("s2", HERE / "02_label_bias_pu.py")
s2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s2)

SEED = 2026
BUDGET = 0.20
AUDIT_FRAC, AUDIT_REPS = 0.10, 10
N_BOOT = 300
AGE_BANDS = [20, 40, 60, 200]


def gb() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_leaf_nodes=15,
                                          min_samples_leaf=50, l2_regularization=1.0,
                                          early_stopping=True, validation_fraction=0.15,
                                          random_state=SEED)


def lr() -> LogisticRegression:
    return LogisticRegression(C=1.0, max_iter=3000)


def fit_predict(kind, Xr, Xs, y, Xr_t, Xs_t):
    """LR uses the standardised matrix, GB the raw one (it handles missing values itself)."""
    if kind == "LR":
        return lr().fit(Xs, y).predict_proba(Xs_t)[:, 1]
    return gb().fit(Xr, y).predict_proba(Xr_t)[:, 1]


def flags(p, age, rule):
    if rule == "global":
        return p >= np.quantile(p, 1 - BUDGET)
    band = np.digitize(age, AGE_BANDS[1:-1])
    f = np.zeros(len(p), bool)
    for b in np.unique(band):
        m = band == b
        f[m] = p[m] >= np.quantile(p[m], 1 - BUDGET)
    return f


def evaluate(y, p, f) -> dict:
    found = (f & (y == 1)).sum()
    return {"auroc": roc_auc_score(y, p), "capture": found / y.sum(),
            "ppv": found / f.sum(), "nns": f.sum() / max(found, 1)}


GROUPS = {
    "age <40": lambda t: t["age"] < 40,
    "age 40-59": lambda t: (t["age"] >= 40) & (t["age"] < 60),
    "age >=60": lambda t: t["age"] >= 60,
    "uninsured": lambda t: t["insured"] == 0,
    "insured": lambda t: t["insured"] == 1,
    "low income": lambda t: t["income_pir"] < 1.3,
    "Hispanic": lambda t: t["race_eth"].isin(["Mexican American", "Other Hispanic"]),
    "NH Black": lambda t: t["race_eth"] == "NH Black",
    "NH White": lambda t: t["race_eth"] == "NH White",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default="data/cohort", type=Path)
    ap.add_argument("--out", default="results", type=Path)
    ap.add_argument("--test-period", default="temporal_test")
    ap.add_argument("--tag", default="step3")
    a = ap.parse_args()
    rng = np.random.default_rng(SEED)

    d = s2.load(a.cohort)
    dev, test = d[d.period == "development"], d[d.period == a.test_period]
    test = test[test.ckd_aware == 0].reset_index(drop=True)        # screen the undiagnosed
    Fdev, Ftest = s2.make_features(dev), s2.make_features(test)
    prep = s2.Prep().fit(Fdev)
    Xs, Xs_t = prep.transform(Fdev), prep.transform(Ftest)
    Xr, Xr_t = Fdev.to_numpy(float), Ftest.to_numpy(float)
    s, y = dev.ckd_aware.to_numpy(int), dev.ckd_true.to_numpy(int)
    yt, age_t = test.ckd_true.to_numpy(int), test.age.to_numpy()
    undiag = np.where(s == 0)[0]

    preds = {}
    for kind in ["LR", "GB"]:
        preds[(kind, "diagnosis")] = fit_predict(kind, Xr, Xs, s, Xr_t, Xs_t)
        preds[(kind, "oracle")] = fit_predict(kind, Xr, Xs, y, Xr_t, Xs_t)
        preds[(kind, "target_hidden")] = fit_predict(kind, Xr[undiag], Xs[undiag], y[undiag], Xr_t, Xs_t)
        reps = []
        for _ in range(AUDIT_REPS):
            idx = rng.choice(len(dev), int(AUDIT_FRAC * len(dev)), replace=False)
            reps.append(fit_predict(kind, Xr[idx], Xs[idx], y[idx], Xr_t, Xs_t))
        # each draw is evaluated as its own model and the metrics are averaged;
        # averaging the predictions would pool labels from several audit samples
        preds[(kind, "audit_10pct")] = reps

    rows, sub = [], []
    for (kind, label), p in preds.items():
        draws = p if isinstance(p, list) else [p]
        for rule in ["global", "age_stratified"]:
            ms = [evaluate(yt, q, flags(q, age_t, rule)) for q in draws]
            m = {k: float(np.mean([x[k] for x in ms])) for k in ms[0]}
            boots = []
            for _ in range(N_BOOT):
                i = rng.integers(0, len(yt), len(yt))
                q = draws[rng.integers(len(draws))]          # draw-to-draw variation in the CI too
                boots.append(evaluate(yt[i], q[i], flags(q[i], age_t[i], rule))["capture"])
            lo, hi = np.percentile(boots, [2.5, 97.5])
            rows.append({"model": kind, "training": label, "rule": rule, **m,
                         "capture_lo": lo, "capture_hi": hi})
            for g, fn in GROUPS.items():
                gm = fn(test).to_numpy()
                if yt[gm].sum() >= 10:
                    caps = [(flags(q, age_t, rule)[gm] & (yt[gm] == 1)).sum() / yt[gm].sum() for q in draws]
                    sub.append({"model": kind, "training": label, "rule": rule, "group": g,
                                "n_hidden": int(yt[gm].sum()), "capture": float(np.mean(caps))})
    main_df = pd.DataFrame(rows).round(3)
    sub_df = pd.DataFrame(sub).round(3)
    a.out.mkdir(parents=True, exist_ok=True)
    main_df.to_csv(a.out / f"{a.tag}_main.csv", index=False)
    sub_df.to_csv(a.out / f"{a.tag}_subgroups.csv", index=False)

    print(f"Test period {a.test_period}, cycles {sorted(test.cycle.unique())} (undiagnosed only): n={len(yt)}, hidden CKD={yt.sum()}, budget={BUDGET:.0%}\n")
    print(main_df.to_string(index=False))
    print("\nHidden-case capture by group")
    print(sub_df.pivot_table(index=["model", "training", "rule"], columns="group",
                             values="capture").round(2).to_string())


if __name__ == "__main__":
    main()
