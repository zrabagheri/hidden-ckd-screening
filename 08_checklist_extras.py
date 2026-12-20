"""
Step 8: extra material for the IJMI machine-learning checklist (IJMEDI).

  * missing rate of every feature in the development period
  * Brier score and calibration curve (temporal test, undiagnosed adults)
  * permutation importance of the 10%-audit gradient-boosting model
  * who the model misses: hidden cases outside vs inside the top 20%
  * run time of the main model fit (for the carbon-footprint item)

Input : data/cohort_ext.csv
Output: results/step8_*.csv, results/figures/figA1_calibration.png
"""
import importlib.util
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import brier_score_loss, roc_auc_score

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("s6", HERE / "06_extensions.py")
s6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s6)
s2, s3 = s6.s2, s6.s3
OUT = HERE / "results"

c = pd.read_csv(HERE / "data/cohort_ext.csv")
X = s2.make_features(c)
dev = (c["period"] == "development").to_numpy()
tst = ((c["period"] == "temporal_test") & (c["ckd_aware"] == 0)).to_numpy()
y = c["ckd_true"].to_numpy().astype(int)
s = c["ckd_aware"].to_numpy().astype(int)

# 1. missingness
miss = X[dev].isna().mean().rename("missing_dev").to_frame()
miss["missing_test"] = X[tst].isna().mean()
miss.round(4).to_csv(OUT / "step8_missingness.csv")

# 2. models and calibration
rng = np.random.default_rng(s6.SEED)
t0 = time.time()
m_audit = s3.gb().fit(X[dev].iloc[idx := rng.choice(dev.sum(), int(0.1 * dev.sum()), replace=False)],
                      y[dev][idx])
t_audit = time.time() - t0
t0 = time.time()
m_diag = s3.gb().fit(X[dev], s[dev])
t_diag = time.time() - t0
m_or = s3.gb().fit(X[dev], y[dev])
rows = []
fig, ax = plt.subplots(figsize=(4.6, 4.2))
ax.plot([0, 0.6], [0, 0.6], ls="--", c="#888", lw=1)
for name, m, col in [("Diagnosis-trained", m_diag, "#d55e00"), ("10% laboratory sample", m_audit, "#0072b2"),
                     ("Laboratory results for everyone", m_or, "#009e73")]:
    p = m.predict_proba(X[tst])[:, 1]
    rows.append({"model": name, "brier": brier_score_loss(y[tst], p), "auroc": roc_auc_score(y[tst], p),
                 "mean_pred": p.mean(), "observed": y[tst].mean()})
    fy, fx = calibration_curve(y[tst], p, n_bins=10, strategy="quantile")
    ax.plot(fx, fy, "o-", ms=4, lw=1.5, c=col, label=name)
ax.set_xlabel("Predicted risk")
ax.set_ylabel("Observed share with hidden CKD")
ax.set_xlim(0, 0.6); ax.set_ylim(0, 0.6)
ax.legend(frameon=False, fontsize=8, loc="upper left")
for sp in ["top", "right"]:
    ax.spines[sp].set_visible(False)
plt.tight_layout()
plt.savefig(OUT / "figures/figA1_calibration.png", dpi=300)
pd.DataFrame(rows).to_csv(OUT / "step8_calibration.csv", index=False)

# 3. permutation importance (AUROC drop, temporal test, undiagnosed)
pi = permutation_importance(m_audit, X[tst], y[tst], scoring="roc_auc", n_repeats=10,
                            random_state=s6.SEED)
imp = pd.DataFrame({"feature": X.columns, "auroc_drop": pi.importances_mean, "sd": pi.importances_std})
imp.sort_values("auroc_drop", ascending=False).to_csv(OUT / "step8_importance.csv", index=False)

# 4. who is missed (top-20% rule, 10%-audit model)
p = m_audit.predict_proba(X[tst])[:, 1]
f = s6.top_flags(p, 0.2)
d = c[tst].reset_index(drop=True)
h = y[tst] == 1
alb_only = (d["egfr"] >= 60) & (d["acr"] >= 30)
grp = []
for lab, mk in [("found", h & f), ("missed", h & ~f)]:
    dd = d[mk]
    grp.append({"group": lab, "n": int(mk.sum()), "age_mean": dd["age"].mean(),
                "under40_pct": (dd["age"] < 40).mean() * 100,
                "albuminuria_only_pct": alb_only[mk].mean() * 100,
                "acr_30_299_pct": ((dd["acr"] >= 30) & (dd["acr"] < 300)).mean() * 100,
                "egfr_lt45_pct": (dd["egfr"] < 45).mean() * 100,
                "diabetes_pct": (dd["told_diabetes"] == 1).mean() * 100,
                "hypertension_pct": (dd["told_htn"] == 1).mean() * 100,
                "female_pct": (dd["female"] == 1).mean() * 100 if "female" in dd else np.nan})
pd.DataFrame(grp).to_csv(OUT / "step8_missed.csv", index=False)

pd.set_option("display.width", 200)
print(miss[miss.missing_dev > 0].round(3).to_string())
print(pd.DataFrame(rows).round(4).to_string())
print(imp.sort_values("auroc_drop", ascending=False).head(10).round(4).to_string())
print(pd.DataFrame(grp).round(1).to_string())
print(f"fit time: audit {t_audit:.1f}s, diagnosis {t_diag:.1f}s; n_features={X.shape[1]}")

# 5. capture by sex (sex as recorded by NHANES, RIAGENDR; used for eGFR and as a feature)
fem = d["female"] == 1
sx = [{"sex": "female" if v else "male", "hidden_n": int((h & (fem == v)).sum()),
       "audit_capture_pct": (f[h & (fem == v)]).mean() * 100,
       "diag_capture_pct": (s6.top_flags(m_diag.predict_proba(X[tst])[:, 1], 0.2)[h & (fem == v)]).mean() * 100}
      for v in [True, False]]
pd.DataFrame(sx).to_csv(OUT / "step8_sex.csv", index=False)
print(pd.DataFrame(sx).round(1).to_string())
