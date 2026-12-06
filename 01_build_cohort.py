"""
Step 1: build the analysis cohort for

  Correcting Diagnosis-Label Bias in Screening for Undiagnosed Chronic Kidney
  Disease: A Positive-Unlabeled Learning Approach with Temporal Validation in NHANES

What it does
  1. Downloads the needed NHANES files for each cycle (cached in ./data/raw).
  2. Merges them into one table per cycle, then stacks the cycles.
  3. Computes eGFR (CKD-EPI 2021, race-free) and urine ACR.
  4. Builds the two labels at the heart of the study:
       ckd_true   : laboratory-defined CKD (eGFR < 60 or ACR >= 30 mg/g)
       ckd_aware  : self-reported diagnosis ("ever told weak/failing kidneys")
     and the derived group ckd_hidden = ckd_true & not ckd_aware.
  5. Assigns each cycle to the development or temporal-test period.
  6. Writes ./data/cohort.parquet (or .csv) and prints a summary table.

Usage
  python 01_build_cohort.py                 # download + build
  python 01_build_cohort.py --raw-dir PATH --no-download   # use XPT files you already have
  python 01_build_cohort.py --preset 2005-2018              # longer, more recent cycles

Notes
  * Only adults aged 20+ (the kidney question is asked of adults); people on dialysis
    and pregnant women are excluded.
  * 2005-2006 serum creatinine is recalibrated as NHANES recommends.
  * CKD from a single measurement overestimates "chronic" disease; this is a
    known limitation of every NHANES CKD study and should be stated in the paper.
  * Features used for screening later must NOT include kidney labs
    (creatinine, ACR, BUN, cystatin C) to avoid target / proxy leakage.
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Cycles and periods
# --------------------------------------------------------------------------
# suffix -> (start year, period). Two presets:
#   "2001-2008": same cycles and split as the mortality paper (default)
#   "2005-2018": longer, more recent alternative
PRESETS = {
    "2001-2008": {
        "B": (2001, "development"),
        "C": (2003, "development"),
        "D": (2005, "development"),
        "E": (2007, "temporal_test"),
    },
    # mortality-paper split plus later cycles as an external (later-period) test
    "2001-2018": {
        "B": (2001, "development"),
        "C": (2003, "development"),
        "D": (2005, "development"),
        "E": (2007, "temporal_test"),
        "F": (2009, "external_test"),
        "G": (2011, "external_test"),
        "H": (2013, "external_test"),
        "I": (2015, "external_test"),
        "J": (2017, "external_test"),
    },
    "2005-2018": {
        "D": (2005, "development"),
        "E": (2007, "development"),
        "F": (2009, "development"),
        "G": (2011, "development"),
        "H": (2013, "temporal_test"),
        "I": (2015, "temporal_test"),
        "J": (2017, "temporal_test"),
    },
}
CYCLES = PRESETS["2001-2008"]

# Early cycles use lab-file numbers instead of names.
ALIASES = {
    ("BIOPRO", "B"): "L40", ("BIOPRO", "C"): "L40",
    ("ALB_CR", "B"): "L16", ("ALB_CR", "C"): "L16",
}
# Variable renames needed in some early lab files.
RENAME = {"LBDSCR": "LBXSCR"}

# File stems needed from every cycle. BPX is optional because the 2017-2018
# cycle also has the oscillometric file BPXO; both are handled below.
FILES = ["DEMO", "KIQ_U", "BIOPRO", "ALB_CR", "BMX", "BPX", "BPQ",
         "DIQ", "MCQ", "HIQ", "SMQ", "HUQ"]
OPTIONAL = {"BPX", "HUQ", "SMQ", "HIQ", "BPQ", "DIQ", "MCQ", "BMX"}

URL_PATTERNS = [
    # current CDC layout
    "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{stem}_{sfx}.xpt",
    # older layout, kept as a fallback
    "https://wwwn.cdc.gov/Nchs/Nhanes/{year}-{year1}/{stem}_{sfx}.XPT",
]


# --------------------------------------------------------------------------
# Download / read
# --------------------------------------------------------------------------
def fetch(stem: str, sfx: str, year: int, raw_dir: Path) -> Path | None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    dest = raw_dir / f"{stem}_{sfx}.xpt"
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    for pat in URL_PATTERNS:
        url = pat.format(year=year, year1=year + 1, stem=stem, sfx=sfx)
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                data = r.read()
            # an HTML error page is not an XPT file
            if data[:6].lower() in (b"<!doct", b"<html>"):
                continue
            dest.write_bytes(data)
            print(f"  downloaded {dest.name}")
            return dest
        except Exception:
            continue
    return None


def read_xpt(path: Path) -> pd.DataFrame:
    df = pd.read_sas(path, format="xport", encoding="latin-1")
    df["SEQN"] = df["SEQN"].astype("int64")
    return df


def find_file(raw_dir: Path, name: str) -> Path:
    """Match NAME.xpt case-insensitively (CDC files come as .XPT or .xpt)."""
    for p in raw_dir.glob("*"):
        if p.name.lower() == f"{name.lower()}.xpt":
            return p
    return raw_dir / f"{name}.xpt"


def load_cycle(sfx: str, year: int, period: str, raw_dir: Path, download: bool) -> pd.DataFrame:
    frames = {}
    stems = FILES + (["BPXO"] if sfx == "J" else [])
    for stem in stems:
        file_stem = ALIASES.get((stem, sfx), stem)
        path = find_file(raw_dir, f"{file_stem}_{sfx}")
        if download and not path.exists():
            path = fetch(file_stem, sfx, year, raw_dir) or path
        if path.exists():
            frames[stem] = read_xpt(path).rename(columns=RENAME)
        elif stem not in OPTIONAL and stem != "BPXO":
            raise FileNotFoundError(
                f"Required file {file_stem}_{sfx}.xpt not found in {raw_dir}. "
                "Download it from the CDC NHANES site or run without --no-download.")
    out = frames["DEMO"]
    for stem, df in frames.items():
        if stem == "DEMO":
            continue
        dup = [c for c in df.columns if c in out.columns and c != "SEQN"]
        out = out.merge(df.drop(columns=dup), on="SEQN", how="left")
    out["cycle"] = f"{year}-{year + 1}"
    out["period"] = period
    return out


# --------------------------------------------------------------------------
# Derived variables
# --------------------------------------------------------------------------
def egfr_ckd_epi_2021(scr: pd.Series, age: pd.Series, female: pd.Series) -> pd.Series:
    """CKD-EPI 2021 creatinine equation (race-free). scr in mg/dL."""
    kappa = np.where(female, 0.7, 0.9)
    alpha = np.where(female, -0.241, -0.302)
    ratio = scr / kappa
    egfr = (142
            * np.minimum(ratio, 1) ** alpha
            * np.maximum(ratio, 1) ** -1.200
            * 0.9938 ** age
            * np.where(female, 1.012, 1.0))
    return pd.Series(egfr, index=scr.index)


def yes_no(s: pd.Series) -> pd.Series:
    """NHANES coding 1=yes, 2=no, 7/9=refused/don't know -> 1/0/NaN."""
    return s.map({1: 1.0, 2: 0.0})


def first_available(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    present = [c for c in cols if c in df.columns]
    if not present:
        return pd.Series(np.nan, index=df.index)
    return df[present].bfill(axis=1).iloc[:, 0]


def mean_of(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    present = [c for c in cols if c in df.columns]
    if not present:
        return pd.Series(np.nan, index=df.index)
    vals = df[present].where(df[present] > 0)  # 0 = unreadable reading
    return vals.mean(axis=1)


def derive(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({"SEQN": df["SEQN"], "cycle": df["cycle"], "period": df["period"]})

    # demographics and survey design
    out["age"] = df["RIDAGEYR"]
    out["female"] = (df["RIAGENDR"] == 2).astype(int)
    out["race_eth"] = df["RIDRETH1"].map({1: "Mexican American", 2: "Other Hispanic",
                                          3: "NH White", 4: "NH Black", 5: "Other/Multi"})
    out["income_pir"] = df.get("INDFMPIR")
    out["education"] = df.get("DMDEDUC2")
    out["wt_mec"] = df["WTMEC2YR"]
    out["psu"] = df["SDMVPSU"]
    out["strata"] = df["SDMVSTRA"]

    # kidney labs (used ONLY to build labels, never as screening features)
    scr = df["LBXSCR"].astype(float)
    is_0506 = df["cycle"] == "2005-2006"
    scr = scr.where(~is_0506, -0.016 + 0.978 * scr)   # NHANES recalibration
    out["scr"] = scr
    out["egfr"] = egfr_ckd_epi_2021(scr, out["age"], out["female"].astype(bool))
    if "URDACT" in df.columns:
        acr = df["URDACT"]
    else:
        acr = pd.Series(np.nan, index=df.index)
    computed = df["URXUMA"] / df["URXUCR"] * 100  # ug/mL / mg/dL * 100 = mg/g
    out["acr"] = acr.fillna(computed)

    # labels
    has_labs = out["egfr"].notna() & out["acr"].notna()
    ckd = (out["egfr"] < 60) | (out["acr"] >= 30)
    out["ckd_true"] = ckd.where(has_labs).astype(float)
    out["ckd_aware"] = yes_no(df["KIQ022"])
    out["ckd_hidden"] = ((out["ckd_true"] == 1) & (out["ckd_aware"] == 0)).astype(float)
    out.loc[out["ckd_true"].isna() | out["ckd_aware"].isna(), "ckd_hidden"] = np.nan
    out["ckd_stage_egfr"] = pd.cut(out["egfr"], [-np.inf, 15, 30, 45, 60, 90, np.inf],
                                   labels=["G5", "G4", "G3b", "G3a", "G2", "G1"])
    out["dialysis_12m"] = yes_no(df["KIQ025"]) if "KIQ025" in df.columns else np.nan

    # candidate screening features (no blood or urine tests)
    out["bmi"] = df.get("BMXBMI")
    out["waist"] = df.get("BMXWAIST")
    # auscultatory readings first; oscillometric (BPXO, 2017-2018 onward) only where none
    out["sbp"] = mean_of(df, ["BPXSY1", "BPXSY2", "BPXSY3"]).fillna(mean_of(df, ["BPXOSY1", "BPXOSY2", "BPXOSY3"]))
    out["dbp"] = mean_of(df, ["BPXDI1", "BPXDI2", "BPXDI3"]).fillna(mean_of(df, ["BPXODI1", "BPXODI2", "BPXODI3"]))
    out["told_htn"] = yes_no(df["BPQ020"]) if "BPQ020" in df.columns else np.nan
    out["htn_meds"] = yes_no(df["BPQ050A"]) if "BPQ050A" in df.columns else np.nan
    out["told_high_chol"] = yes_no(df["BPQ080"]) if "BPQ080" in df.columns else np.nan
    out["told_diabetes"] = yes_no(df["DIQ010"]) if "DIQ010" in df.columns else np.nan
    for col, name in [("MCQ160B", "chf"), ("MCQ160C", "chd"),
                      ("MCQ160E", "heart_attack"), ("MCQ160F", "stroke")]:
        out[name] = yes_no(df[col]) if col in df.columns else np.nan
    out["ever_smoker"] = yes_no(df["SMQ020"]) if "SMQ020" in df.columns else np.nan
    out["insured"] = yes_no(first_available(df, ["HIQ011", "HID010"]))  # HID010 in 2001-2004
    out["self_rated_health"] = first_available(df, ["HUQ010"]).where(lambda s: s <= 5)
    # HUQ050 (to 2011-2012): 0, 1, 2-3, 4-9, 10-12, 13+ visits -> codes 0-5.
    # HUQ051 (2013 onward): 0, 1, 2-3, 4-5, 6-7, 8-9, 10-12, 13-15, 16+ -> codes 0-8.
    # Map HUQ051 onto the HUQ050 scale so the feature means the same in every cycle.
    huq050 = df["HUQ050"].where(df["HUQ050"] < 77) if "HUQ050" in df.columns else pd.Series(np.nan, index=df.index)
    huq051 = df["HUQ051"].where(df["HUQ051"] < 77) if "HUQ051" in df.columns else pd.Series(np.nan, index=df.index)
    huq051 = huq051.round().map({0: 0, 1: 1, 2: 2, 3: 3, 4: 3, 5: 3, 6: 4, 7: 5, 8: 5})
    out["healthcare_visits"] = huq050.round().fillna(huq051)
    out["pregnant"] = (df["RIDEXPRG"] == 1).astype(int) if "RIDEXPRG" in df.columns else 0

    return out


def build_cohort(raw: pd.DataFrame) -> pd.DataFrame:
    d = derive(raw)
    n0 = len(d)
    d = d[d["age"] >= 20]
    n1 = len(d)
    d = d[d["ckd_true"].notna() & d["ckd_aware"].notna()]
    n2 = len(d)
    d = d[d["dialysis_12m"] != 1]          # dialysis patients are not "hidden"
    n3 = len(d)
    d = d[d["pregnant"] != 1]              # pregnancy alters albuminuria and eGFR
    n4 = len(d)
    print("\nFlow of participants")
    print(f"  all participants            {n0:>7}")
    print(f"  aged 20+                    {n1:>7}")
    print(f"  with kidney labs + question {n2:>7}")
    print(f"  excluding dialysis          {n3:>7}")
    print(f"  excluding pregnant          {n4:>7}")
    return d.reset_index(drop=True)


def summary(d: pd.DataFrame) -> pd.DataFrame:
    """Survey-weighted prevalence of CKD and awareness by period."""
    rows = []
    for period, g in d.groupby("period"):
        w = g["wt_mec"]
        ckd = g["ckd_true"] == 1
        rows.append({
            "period": period,
            "n": len(g),
            "n_ckd": int(ckd.sum()),
            "CKD prevalence (weighted %)": 100 * w[ckd].sum() / w.sum(),
            "aware among CKD (weighted %)": 100 * w[ckd & (g["ckd_aware"] == 1)].sum() / w[ckd].sum(),
            "hidden among CKD (weighted %)": 100 * w[g["ckd_hidden"] == 1].sum() / w[ckd].sum(),
        })
    # note: pooled cycles need weights divided by the number of cycles for
    # population totals; percentages are unaffected.
    return pd.DataFrame(rows).round(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/raw", type=Path)
    ap.add_argument("--out", default="data/cohort", type=Path)
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--preset", default="2001-2008", choices=sorted(PRESETS))
    args = ap.parse_args()

    frames = []
    for sfx, (year, period) in PRESETS[args.preset].items():
        if args.no_download and not find_file(args.raw_dir, f"DEMO_{sfx}").exists():
            print(f"Cycle {year}-{year + 1}: files not found, skipped")
            continue
        print(f"Cycle {year}-{year + 1} ({period})")
        frames.append(load_cycle(sfx, year, period, args.raw_dir, download=not args.no_download))
    raw = pd.concat(frames, ignore_index=True, sort=False)

    cohort = build_cohort(raw)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    try:
        cohort.to_parquet(args.out.with_suffix(".parquet"), index=False)
        print(f"\nSaved {args.out.with_suffix('.parquet')}")
    except Exception:
        cohort.to_csv(args.out.with_suffix(".csv"), index=False)
        print(f"\nSaved {args.out.with_suffix('.csv')}")

    print("\nCKD awareness by period")
    print(summary(cohort).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
