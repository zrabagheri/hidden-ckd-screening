"""
Step 7: (a) model vs a simple risk-factor count at the same 20% budget;
(b) the model as an add-on to the guideline rule: test everyone the rule flags, then the
highest-risk rule-negative adults until an extra 5% or 10% of the population is tested.
Output: results/step7_simple.csv, results/step7_addon.csv
"""
import importlib.util
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("s6", HERE / "06_extensions.py")
s6 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s6)
s2, s3 = s6.s2, s6.s3

rng = np.random.default_rng(s6.SEED)
c = pd.read_csv(HERE / "data/cohort_ext.csv")
c21 = pd.read_csv(HERE / "data/cohort_2021.csv"); c21["period"] = "external_2021"
allc = pd.concat([c, c21], ignore_index=True)
X = s2.make_features(allc)
dev = (allc["period"] == "development").to_numpy()
y = allc["ckd_true"].to_numpy().astype(int)
n = dev.sum()
preds = []
for r in range(s6.REPS):
    idx = rng.choice(n, int(0.10 * n), replace=False)
    preds.append(s3.gb().fit(X[dev].iloc[idx], y[dev][idx]).predict_proba(X)[:, 1])

def simple_score(d):
    f = lambda col: (d[col].fillna(0) == 1).astype(float)
    k = f("told_diabetes") + f("told_htn") + (d["age"] >= 60) + f("chf") + f("chd") + f("heart_attack") + f("stroke")
    return (k + d["age"].clip(upper=80) / 1000).to_numpy()      # age breaks ties

srows, arows = [], []
for pname, code in [("Temporal test 2007-2008", "temporal_test"), ("External 2009-2018", "external_test"),
                    ("External 2021-2023", "external_2021")]:
    m = ((allc["period"] == code) & (allc["ckd_aware"] == 0)).to_numpy()
    yt = y[m]; dt = allc[m].reset_index(drop=True)
    sc = simple_score(dt)
    row = {"period": pname, "simple_auroc": roc_auc_score(yt, sc)}
    for b in [0.10, 0.20, 0.30]:
        row[f"simple_capture_{int(b*100)}"] = s6.capture(s6.top_flags(sc, b), yt)
        row[f"model_capture_{int(b*100)}"] = np.mean([s6.capture(s6.top_flags(p[m], b), yt) for p in preds])
    row["model_auroc"] = np.mean([roc_auc_score(yt, p[m]) for p in preds])
    srows.append(row)
    r2 = s6.rules(dt)["Rule 2: diabetes, hypertension or age >= 60"]
    neg = ~r2
    for extra in [0.0, 0.05, 0.10]:
        caps, caps_young = [], []
        k = int(round(extra * len(yt)))
        for p in preds:
            f = r2.copy()
            if k:
                pn = np.where(neg)[0]
                top = pn[np.argsort(-p[m][pn])[:k]]
                f[top] = True
            caps.append(s6.capture(f, yt))
            young = (dt["age"] < 40).to_numpy()
            caps_young.append(s6.capture(f[young], yt[young]))
        arows.append({"period": pname, "extra_share": extra, "share_tested": r2.mean() + extra,
                      "capture": np.mean(caps), "capture_under40": np.mean(caps_young),
                      "hidden_outside_rule": yt[neg].sum() / yt.sum()})
pd.set_option("display.width", 250)
print(pd.DataFrame(srows).round(3).to_string()); print(pd.DataFrame(arows).round(3).to_string())
pd.DataFrame(srows).to_csv(HERE / "results/step7_simple.csv", index=False)
pd.DataFrame(arows).to_csv(HERE / "results/step7_addon.csv", index=False)
