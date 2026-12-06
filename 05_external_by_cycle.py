"""
Step 5: external validation of the development-period models on each later cycle.

Runs 03_improve.py once per cycle of the external period (2009-2010 ... 2017-2018)
and collects the headline numbers into results/ext_by_cycle.csv.
Input: data/cohort_ext from `01_build_cohort.py --preset 2001-2018`.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
CYCLES = ["2009-2010", "2011-2012", "2013-2014", "2015-2016", "2017-2018"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default="data/cohort_ext", type=Path)
    ap.add_argument("--out", default="results", type=Path)
    a = ap.parse_args()
    d = pd.read_csv(a.cohort.with_suffix(".csv"))
    tmp = a.cohort.parent / "tmp_cycle"
    rows = []
    for c in CYCLES:
        t = d.copy()
        t.loc[t.cycle == c, "period"] = "cycle_test"
        t.to_csv(tmp.with_suffix(".csv"), index=False)
        subprocess.run([sys.executable, str(HERE / "03_improve.py"), "--cohort", str(tmp),
                        "--out", str(a.out), "--test-period", "cycle_test", "--tag", f"ext_{c}"],
                       check=True, capture_output=True)
        m = pd.read_csv(a.out / f"ext_{c}_main.csv")
        s = pd.read_csv(a.out / f"ext_{c}_subgroups.csv")

        def g(tr, rule="global"):
            return m[(m.model == "GB") & (m.training == tr) & (m.rule == rule)].iloc[0]

        def sg(tr, rule, grp):
            return s[(s.model == "GB") & (s.training == tr) & (s.rule == rule) & (s.group == grp)].capture.iloc[0]

        rows.append(dict(cycle=c, auc_diag=g("diagnosis").auroc, auc_audit=g("audit_10pct").auroc,
                         auc_oracle=g("oracle").auroc, cap_diag=g("diagnosis").capture,
                         cap_audit=g("audit_10pct").capture,
                         cap_strat=g("audit_10pct", "age_stratified").capture,
                         u40_glob=sg("audit_10pct", "global", "age <40"),
                         u40_strat=sg("audit_10pct", "age_stratified", "age <40"),
                         unins_glob=sg("audit_10pct", "global", "uninsured"),
                         unins_strat=sg("audit_10pct", "age_stratified", "uninsured")))
    tmp.with_suffix(".csv").unlink(missing_ok=True)
    out = pd.DataFrame(rows).round(3)
    out.to_csv(a.out / "ext_by_cycle.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
