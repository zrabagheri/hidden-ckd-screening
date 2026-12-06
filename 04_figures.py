"""
Step 4: paper figures and Table 1.

Reads data/cohort and results/ from steps 1-3, writes results/figures/*.png and
results/table1.csv. Figure 4b recomputes the GB audit model to trace the trade-off
between total hidden cases found and fairness across age.
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
s2 = _load("s2", "02_label_bias_pu.py")
s3 = _load("s3", "03_improve.py")

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "Liberation Sans", "font.size": 9, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
    "hatch.linewidth": 0.8,
})

FMT = {"ext": "png", "dpi": 300}


def save(fig, out, name):
    """Save without in-figure titles (captions live in the manuscript)."""
    kw = {"dpi": FMT["dpi"]}
    if FMT["ext"] == "tiff":
        kw["pil_kwargs"] = {"compression": "tiff_lzw"}
    fig.savefig(out / f"{name}.{FMT['ext']}", **kw)
    plt.close(fig)


def wmean(x, w):
    m = x.notna()
    return float((x[m] * w[m]).sum() / w[m].sum())


def table1(d: pd.DataFrame) -> pd.DataFrame:
    grp = np.select([d.ckd_true == 0, d.ckd_aware == 1], ["No CKD", "CKD, aware"], "CKD, hidden")
    rows = {}
    for g in ["No CKD", "CKD, aware", "CKD, hidden"]:
        x = d[grp == g]; w = x.wt_mec
        rows[g] = {
            "n (unweighted)": len(x),
            "Age, mean (y)": wmean(x.age, w),
            "Female, %": 100 * wmean(x.female, w),
            "NH Black, %": 100 * wmean((x.race_eth == "NH Black").astype(float), w),
            "Hispanic, %": 100 * wmean(x.race_eth.isin(["Mexican American", "Other Hispanic"]).astype(float), w),
            "Income-to-poverty < 1.3, %": 100 * wmean((x.income_pir < 1.3).astype(float).where(x.income_pir.notna()), w),
            "Uninsured, %": 100 * wmean((x.insured == 0).astype(float).where(x.insured.notna()), w),
            "Told hypertension, %": 100 * wmean(x.told_htn, w),
            "Told diabetes, %": 100 * wmean(x.told_diabetes, w),
            "BMI, mean": wmean(x.bmi, w),
            "eGFR, median": float(x.egfr.median()),
            "eGFR < 60, %": 100 * wmean((x.egfr < 60).astype(float), w),
            "ACR >= 30 mg/g, %": 100 * wmean((x.acr >= 30).astype(float), w),
        }
    return pd.DataFrame(rows).round(1)


def fig1(d, out):
    ck = d[d.ckd_true == 1].copy()
    ck["cat"] = np.where(ck.egfr >= 60, "eGFR ≥60\n(albuminuria only)",
                         ck.ckd_stage_egfr.astype(str).map({"G3a": "G3a\n(45–59)", "G3b": "G3b\n(30–44)",
                                                             "G4": "G4\n(15–29)", "G5": "G5\n(<15)"}))
    order = ["eGFR ≥60\n(albuminuria only)", "G3a\n(45–59)", "G3b\n(30–44)", "G4\n(15–29)", "G5\n(<15)"]
    rows = [(c, 100 * wmean(ck.ckd_aware[ck.cat == c], ck.wt_mec[ck.cat == c]), int((ck.cat == c).sum()))
            for c in order if (ck.cat == c).any()]
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    xs = np.arange(len(rows))
    ax.bar(xs, [r[1] for r in rows], width=0.6, color=BLUE)
    for x, (c, v, n) in zip(xs, rows):
        ax.text(x, v + 1.5, f"{v:.0f}%", ha="center", color=INK, fontsize=8.5)
    ax.set_xticks(xs, [f"{r[0]}\nn={r[2]}" for r in rows], fontsize=8)
    ax.set_ylim(0, 100); ax.set_ylabel("Aware of kidney disease (%)")
    ax.grid(axis="x", visible=False)
    save(fig, out, "fig1_awareness_by_stage")


def fig2(m3, out):
    sel = m3[(m3.model == "GB") & (m3.rule == "global")].set_index("training")
    order = [("diagnosis", "Trained on diagnosis\n(what records contain)"),
             ("audit_10pct", "Trained on lab tests\nfor 10% of people"),
             ("target_hidden", "Trained on lab tests,\nundiagnosed only"),
             ("oracle", "Trained on lab tests\nfor everyone")]
    fig, ax = plt.subplots(figsize=(5.4, 2.8))
    ys = np.arange(len(order))[::-1]
    for y, (k, lab) in zip(ys, order):
        r = sel.loc[k]
        c = ORANGE if k == "diagnosis" else BLUE
        ax.barh(y, 100 * r.capture, height=0.55, color=c, hatch="////" if k == "diagnosis" else None,
                edgecolor="white", linewidth=0)
        ax.errorbar(100 * r.capture, y, xerr=[[100 * (r.capture - r.capture_lo)], [100 * (r.capture_hi - r.capture)]],
                    color=INK, capsize=2.5, lw=1)
        ax.text(100 * r.capture_hi + 1.2, y, f"{100 * r.capture:.0f}%", va="center", color=INK, fontsize=8.5)
    ax.set_yticks(ys, [o[1] for o in order], fontsize=8)
    ax.set_xlim(0, 70); ax.set_xlabel("Hidden CKD cases found when screening the top 20% (%)")
    ax.grid(axis="y", visible=False)
    save(fig, out, "fig2_hidden_capture")


def fig3(curve, main2, out):
    c = curve.copy()
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    for model, color, lab, mk, ls in [("audit_only", BLUE, "Lab-audit sample only", "o", "-"),
                                      ("pu_twopart", AQUA, "Two-part PU (diagnosis + audit)", "s", ":")]:
        g = c[c.model == model].sort_values("audit_fraction")
        x = 100 * g.audit_fraction
        ax.plot(x, g.auroc_mean, color=color, lw=2, marker=mk, ls=ls, ms=5, label=lab)
        ax.fill_between(x, g.auroc_mean - g.auroc_std, g.auroc_mean + g.auroc_std, color=color, alpha=0.12, lw=0)
    for k, lab in [("oracle", "Lab tests for everyone"), ("diagnosis", "Diagnosis label")]:
        v = main2.loc[k, "auroc"]
        ax.axhline(v, color=INK2, lw=1, ls="--")
        ax.text(1, v + 0.002, f"{lab} ({v:.2f})", va="bottom", color=INK2, fontsize=7.5)
    ax.set_xlim(0, 52); ax.set_xticks([5, 10, 25, 50]); ax.set_ylim(0.74, 0.80)
    ax.set_xlabel("Share of development sample with lab tests (%)"); ax.set_ylabel("AUROC (temporal test)")
    ax.legend(loc="center right", fontsize=7.5)
    save(fig, out, "fig3_audit_curve")


def tradeoff(d):
    """GB model on a 10% audit; blend global rank with within-age-band rank."""
    rng = np.random.default_rng(s3.SEED)
    dev, test = d[d.period == "development"], d[d.period == "temporal_test"]
    test = test[test.ckd_aware == 0].reset_index(drop=True)
    Fd, Ft = s2.make_features(dev), s2.make_features(test)
    y, yt = dev.ckd_true.to_numpy(int), test.ckd_true.to_numpy(int)
    idx = rng.choice(len(dev), int(0.10 * len(dev)), replace=False)
    p = s3.gb().fit(Fd.to_numpy(float)[idx], y[idx]).predict_proba(Ft.to_numpy(float))[:, 1]
    age = test.age.to_numpy(); band = np.digitize(age, s3.AGE_BANDS[1:-1])
    r_glob = pd.Series(p).rank(pct=True).to_numpy()
    r_band = pd.Series(p).groupby(band).rank(pct=True).to_numpy()
    rows = []
    for a in np.linspace(0, 1, 11):
        score = (1 - a) * r_glob + a * r_band
        f = score >= np.quantile(score, 1 - s3.BUDGET)
        hid = yt == 1
        rows.append({"alpha": a, "overall": f[hid].mean(),
                     "under60": f[hid & (age < 60)].mean(), "over60": f[hid & (age >= 60)].mean()})
    return pd.DataFrame(rows)


def fig4(sub3, d, out):
    s = sub3[(sub3.model == "GB") & (sub3.training == "audit_10pct")]
    groups = ["age <40", "age 40-59", "age >=60", "uninsured", "insured", "low income"]
    labels = ["Age <40", "Age 40–59", "Age ≥60", "Uninsured", "Insured", "Low income"]
    g = s.pivot(index="group", columns="rule", values="capture").reindex(groups)
    tr = tradeoff(d)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.0, 3.2), gridspec_kw={"width_ratios": [1.35, 1]})
    xs = np.arange(len(groups)); w = 0.36
    a1.bar(xs - w / 2 - 0.01, 100 * g["global"], w, color=BLUE, label="Top 20% overall")
    a1.bar(xs + w / 2 + 0.01, 100 * g["age_stratified"], w, color=ORANGE, hatch="////", edgecolor="white",
           linewidth=0, label="Top 20% within each age band")
    a1.set_xticks(xs, labels, fontsize=8); a1.set_ylim(0, 100)
    a1.set_ylabel("Hidden CKD cases found (%)"); a1.grid(axis="x", visible=False)
    a1.set_title("a", loc="left", fontsize=11, fontweight="bold", color=INK)
    a1.legend(loc="upper center", ncol=2, fontsize=7.5, bbox_to_anchor=(0.5, 1.0))
    a2.plot(100 * tr.overall, 100 * tr.under60, color=BLUE, lw=2, marker="o", ms=5)
    for _, r in tr.iloc[[0, 5, 10]].iterrows():
        a2.annotate(f"blend {r.alpha:.1f}", (100 * r.overall, 100 * r.under60), textcoords="offset points",
                    xytext=(6, 4), fontsize=7.5, color=INK2)
    a2.set_xlabel("All hidden cases found (%)"); a2.set_ylabel("Hidden cases <60 y found (%)")
    a2.set_title("b", loc="left", fontsize=11, fontweight="bold", color=INK)
    fig.tight_layout()
    save(fig, out, "fig4_equity")
    return tr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default="data/cohort", type=Path)
    ap.add_argument("--res", default="results", type=Path)
    ap.add_argument("--format", default="png", choices=["png", "tiff"])
    ap.add_argument("--dpi", default=300, type=int)
    a = ap.parse_args()
    FMT.update(ext=a.format, dpi=a.dpi)
    out = a.res / "figures"; out.mkdir(parents=True, exist_ok=True)
    d = s2.load(a.cohort)
    t1 = table1(d); t1.to_csv(a.res / "table1.csv"); print(t1.to_string())
    fig1(d, out)
    fig2(pd.read_csv(a.res / "step3_main.csv"), out)
    hdr = pd.read_csv(a.res / "step2_audit_curve.csv", header=None, nrows=2)
    names = ["audit_fraction", "model"] + [f"{m}_{st}" for m, st in zip(hdr.iloc[0, 2:], hdr.iloc[1, 2:])]
    curve = pd.read_csv(a.res / "step2_audit_curve.csv", header=None, skiprows=3, names=names)
    fig3(curve, pd.read_csv(a.res / "step2_main.csv", index_col=0), out)
    tr = fig4(pd.read_csv(a.res / "step3_subgroups.csv"), d, out)
    tr.round(3).to_csv(a.res / "tradeoff_curve.csv", index=False); print(tr.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
