"""
Step 6: analyses added after the first submissions.

  A. Guideline rules: compare the models with testing everyone who has diagnosed
     diabetes or hypertension (rule 1), or that or age >= 60 (rule 2), at the same
     share of people screened.
  B. Non-random audit: the 10% lab-tested sample is drawn mostly from older adults and
     people with diabetes or hypertension, as routine testing is; with and without
     inverse-probability weighting.
  C. Survey-weighted AUROC and hidden-case capture.
  D. Net benefit (decision curve) among undiagnosed adults.
  E. Persistent CKD: 2009-2010 participants with a second urine sample; albuminuria
     counts only if both samples have ACR >= 30 mg/g.
  F. Post-pandemic external test: NHANES August 2021 - August 2023.

Input : data/cohort_ext.csv, data/cohort_2021.csv, data/raw/ALB_CR_F.xpt
Output: results/step6_*.csv
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


s2 = _load("s2", "02_label_bias_pu.py")
s3 = _load("s3", "03_improve.py")

SEED = 2026
BUDGET = 0.20
REPS = 10
N_BOOT = 300
OR_BIAS = 4.0          # odds of being tested: x4 for age >= 60, diabetes, hypertension
OUT = HERE / "results"


# ---------------------------------------------------------------- helpers
def wquantile(x, w, q):
    o = np.argsort(x)
    cw = np.cumsum(w[o]) / w.sum()
    return x[o][np.searchsorted(cw, q)]


def top_flags(p, frac, w=None):
    thr = np.quantile(p, 1 - frac) if w is None else wquantile(p, w, 1 - frac)
    return p >= thr


def capture(f, y, w=None):
    w = np.ones(len(y)) if w is None else w
    return (w * (f & (y == 1))).sum() / (w * (y == 1)).sum()


def net_benefit(f, y, pt):
    n = len(y)
    tp = (f & (y == 1)).sum() / n
    fp = (f & (y == 0)).sum() / n
    return tp - fp * pt / (1 - pt)


def rules(d):
    dm = d["told_diabetes"].fillna(0) == 1
    htn = d["told_htn"].fillna(0) == 1
    r1 = (dm | htn).to_numpy()
    r2 = (dm | htn | (d["age"] >= 60)).to_numpy()
    return {"Rule 1: diabetes or hypertension": r1,
            "Rule 2: diabetes, hypertension or age >= 60": r2}


def biased_audit(d, frac, rng):
    """Selection probability with odds x OR_BIAS per risk factor, scaled to mean = frac."""
    z = (np.log(OR_BIAS) * ((d["age"] >= 60).astype(float)
                            + (d["told_diabetes"].fillna(0) == 1)
                            + (d["told_htn"].fillna(0) == 1))).to_numpy()
    lo, hi = -20.0, 20.0
    for _ in range(100):                     # intercept so that mean probability = frac
        mid = (lo + hi) / 2
        if (1 / (1 + np.exp(-(mid + z)))).mean() > frac:
            hi = mid
        else:
            lo = mid
    pi = 1 / (1 + np.exp(-(lo + z)))
    take = rng.random(len(pi)) < pi
    return np.where(take)[0], pi


# ---------------------------------------------------------------- main
def main():
    rng = np.random.default_rng(SEED)
    c = pd.read_csv(HERE / "data/cohort_ext.csv")
    c21 = pd.read_csv(HERE / "data/cohort_2021.csv")
    c21["period"] = "external_2021"
    alb2 = pd.read_sas(HERE / "data/raw/ALB_CR_F.xpt", format="xport")[["SEQN", "URDACT2"]]
    c = c.merge(alb2, on="SEQN", how="left")
    allc = pd.concat([c, c21], ignore_index=True)

    X = s2.make_features(allc)
    dev = (allc["period"] == "development").to_numpy()
    Xd = X[dev]
    y = allc["ckd_true"].to_numpy().astype(int)
    s = allc["ckd_aware"].to_numpy().astype(int)
    dd = allc[dev].reset_index(drop=True)

    def gbfit(idx_rows, labels, weights=None):
        m = s3.gb()
        m.fit(Xd.iloc[idx_rows], labels, sample_weight=weights)
        return m.predict_proba(X)[:, 1]

    all_dev = np.arange(dev.sum())
    preds = {"Diagnosis": gbfit(all_dev, s[dev]),
             "Oracle": gbfit(all_dev, y[dev])}
    rand, bias, ipw = [], [], []
    for r in range(REPS):
        n = len(all_dev)
        idx = rng.choice(n, int(0.10 * n), replace=False)
        rand.append(gbfit(idx, y[dev][idx]))
        bidx, pi = biased_audit(dd, 0.10, rng)
        bias.append(gbfit(bidx, y[dev][bidx]))
        ipw.append(gbfit(bidx, y[dev][bidx], 1 / pi[bidx]))
    reps = {"10% random audit": rand, "10% risk-based audit": bias,
            "10% risk-based audit + IPW": ipw}

    periods = {"Temporal test 2007-2008": allc["period"] == "temporal_test",
               "External 2009-2018": allc["period"] == "external_test",
               "External 2021-2023": allc["period"] == "external_2021"}

    # A-D: undiagnosed adults in each test period
    main_rows, rule_rows, nb_rows = [], [], []
    for pname, pm in periods.items():
        m = (pm & (allc["ckd_aware"] == 0)).to_numpy()
        yt, wt = y[m], allc.loc[m, "wt_mec"].to_numpy()
        dt = allc[m].reset_index(drop=True)

        def model_stats(name, plist):
            r = {"period": pname, "model": name}
            vals = []
            for p in plist:
                pt = p[m]
                f = top_flags(pt, BUDGET)
                fw = top_flags(pt, BUDGET, wt)
                vals.append([roc_auc_score(yt, pt), capture(f, yt),
                             roc_auc_score(yt, pt, sample_weight=wt), capture(fw, yt, wt)])
            v = np.mean(vals, axis=0)
            r.update(auroc=v[0], capture20=v[1], auroc_weighted=v[2], capture20_weighted=v[3],
                     n=int(m.sum()), hidden=int(yt.sum()))
            return r

        for name, p in preds.items():
            main_rows.append(model_stats(name, [p]))
        for name, plist in reps.items():
            main_rows.append(model_stats(name, plist))

        # guideline rules vs models at the same share screened
        for rname, rf in rules(dt).items():
            frac = rf.mean()
            row = {"period": pname, "rule": rname, "share_screened": frac,
                   "rule_capture": capture(rf, yt), "rule_ppv": yt[rf].mean(),
                   "rule_capture_weighted": capture(rf, yt, wt)}
            for name, plist in [("Diagnosis", [preds["Diagnosis"]]),
                                ("10% random audit", rand), ("Oracle", [preds["Oracle"]])]:
                caps, ppvs = [], []
                for p in plist:
                    f = top_flags(p[m], frac)
                    caps.append(capture(f, yt))
                    ppvs.append(yt[f].mean())
                row[f"{name} capture"] = np.mean(caps)
                row[f"{name} ppv"] = np.mean(ppvs)
            # bootstrap CI of (audit model - rule) capture, first audit draw
            pa = rand[0][m]
            fa = top_flags(pa, frac)
            diffs = []
            for _ in range(N_BOOT):
                b = rng.integers(0, len(yt), len(yt))
                fb = top_flags(pa[b], frac)
                diffs.append(capture(fb, yt[b]) - capture(rf[b], yt[b]))
            row["audit_minus_rule_lo"], row["audit_minus_rule_hi"] = np.percentile(diffs, [2.5, 97.5])
            rule_rows.append(row)

        # D: net benefit at risk thresholds (probabilities as decision thresholds)
        for ptv in [0.05, 0.10, 0.15, 0.20, 0.30]:
            r = {"period": pname, "threshold": ptv,
                 "Test all": net_benefit(np.ones(len(yt), bool), yt, ptv),
                 "Rule 2": net_benefit(rules(dt)["Rule 2: diabetes, hypertension or age >= 60"], yt, ptv)}
            for name, plist in [("Diagnosis", [preds["Diagnosis"]]), ("Oracle", [preds["Oracle"]]),
                                ("10% random audit", rand)]:
                r[name] = np.mean([net_benefit(p[m] >= ptv, yt, ptv) for p in plist])
                r[f"{name} share flagged"] = np.mean([(p[m] >= ptv).mean() for p in plist])
            nb_rows.append(r)

    # E: persistent CKD, 2009-2010 with a second urine sample
    m = ((allc["cycle"] == "2009-2010") & (allc["ckd_aware"] == 0) & allc["URDACT2"].notna()).to_numpy()
    sub = allc[m]
    y_pers = ((sub["egfr"] < 60) | ((sub["acr"] >= 30) & (sub["URDACT2"] >= 30))).astype(int).to_numpy()
    y_single = y[m]
    pers_rows = []
    for name, plist in [("Diagnosis", [preds["Diagnosis"]]), ("10% random audit", rand),
                        ("Oracle", [preds["Oracle"]])]:
        pers_rows.append({"model": name, "n": int(m.sum()), "hidden_single": int(y_single.sum()),
                          "hidden_persistent": int(y_pers.sum()),
                          "auroc_single": np.mean([roc_auc_score(y_single, p[m]) for p in plist]),
                          "auroc_persistent": np.mean([roc_auc_score(y_pers, p[m]) for p in plist]),
                          "capture20_single": np.mean([capture(top_flags(p[m], BUDGET), y_single) for p in plist]),
                          "capture20_persistent": np.mean([capture(top_flags(p[m], BUDGET), y_pers) for p in plist])})
    alb1 = (sub["acr"] >= 30)
    conf = (alb1 & (sub["URDACT2"] >= 30)).sum() / alb1.sum()

    OUT.mkdir(exist_ok=True)
    pd.DataFrame(main_rows).to_csv(OUT / "step6_models.csv", index=False)
    pd.DataFrame(rule_rows).to_csv(OUT / "step6_rules.csv", index=False)
    pd.DataFrame(nb_rows).to_csv(OUT / "step6_net_benefit.csv", index=False)
    pd.DataFrame(pers_rows).to_csv(OUT / "step6_persistent.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(pd.DataFrame(main_rows).round(3).to_string())
    print(pd.DataFrame(rule_rows).round(3).to_string())
    print(pd.DataFrame(nb_rows).round(4).to_string())
    print(pd.DataFrame(pers_rows).round(3).to_string())
    print(f"albuminuria confirmed on second sample: {conf:.3f} (n={int(alb1.sum())})")




def extra():
    """Budget needed to match each rule's capture; equity in 2021-2023."""
    rng = np.random.default_rng(SEED)
    c = pd.read_csv(HERE / "data/cohort_ext.csv")
    c21 = pd.read_csv(HERE / "data/cohort_2021.csv")
    c21["period"] = "external_2021"
    allc = pd.concat([c, c21], ignore_index=True)
    X = s2.make_features(allc)
    dev = (allc["period"] == "development").to_numpy()
    y = allc["ckd_true"].to_numpy().astype(int)
    n = dev.sum()
    preds = []
    for r in range(REPS):
        idx = rng.choice(n, int(0.10 * n), replace=False)
        m = s3.gb().fit(X[dev].iloc[idx], y[dev][idx])
        preds.append(m.predict_proba(X)[:, 1])
    rows, eq = [], []
    for pname, code in [("Temporal test 2007-2008", "temporal_test"),
                        ("External 2009-2018", "external_test"),
                        ("External 2021-2023", "external_2021")]:
        mk = ((allc["period"] == code) & (allc["ckd_aware"] == 0)).to_numpy()
        yt = y[mk]
        dt = allc[mk].reset_index(drop=True)
        for rname, rf in rules(dt).items():
            target = capture(rf, yt)
            need = []
            for p in preds:
                pt = p[mk]
                o = np.argsort(-pt)
                cum = np.cumsum(yt[o]) / yt.sum()
                need.append((np.searchsorted(cum, target) + 1) / len(pt))
            rows.append({"period": pname, "rule": rname, "rule_share": rf.mean(),
                         "rule_capture": target, "model_share_needed": np.mean(need)})
        if code == "external_2021":
            age = dt["age"].to_numpy()
            groups = {"age <40": age < 40, "uninsured": (dt["insured"] == 0).to_numpy()}
            for rule in ["global", "age"]:
                vals = {g: [] for g in groups}
                tot = []
                for p in preds:
                    f = s3.flags(p[mk], age, rule)
                    tot.append(capture(f, yt))
                    for g, gm in groups.items():
                        vals[g].append(capture(f[gm], yt[gm]))
                eq.append({"rule": rule, "total": np.mean(tot),
                           **{g: np.mean(v) for g, v in vals.items()},
                           **{f"{g} hidden n": int(yt[gm].sum()) for g, gm in groups.items()}})
    pd.DataFrame(rows).to_csv(OUT / "step6_rule_equivalence.csv", index=False)
    pd.DataFrame(eq).to_csv(OUT / "step6_equity_2021.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string())
    print(pd.DataFrame(eq).round(3).to_string())


if __name__ == "__main__":
    main()
    extra()
