# Hidden CKD screening: correcting diagnosis-label bias (NHANES 2001–2023)

Code for the manuscript **"Correcting Diagnosis-Label Bias in Screening for Undiagnosed
Chronic Kidney Disease: A Machine Learning Study with Temporal and External Validation in NHANES 2001–2023"**
(Zahra Bagheri, under review).

## The question

About nine in ten US adults with chronic kidney disease (CKD) do not know they have it.
Screening models are usually trained on recorded or self-reported diagnoses, so people
with hidden disease enter training labelled as healthy. This project measures what that
costs, tests ways to fix it, and checks who an accurate model leaves behind.

- **Truth:** laboratory-defined CKD, eGFR < 60 (CKD-EPI 2021, race-free) or urine ACR ≥ 30 mg/g
- **Proxy:** "Have you ever been told you had weak or failing kidneys?" (KIQ022)
- **Hidden CKD:** laboratory-defined CKD without a diagnosis
- **Cohort:** 42,918 non-pregnant adults aged 20+ with complete kidney labs (development 2001–2006, temporal test 2007–2008, external test 2009–2018)
- **Features:** questionnaire, body measurements and blood pressure only; kidney labs are never features

## Main results

| | Temporal test 2007–2008 | External test 2009–2018 |
| --- | --- | --- |
| Adults with CKD who are unaware (weighted) | 91.8% | 90.5% |
| AUROC, trained on diagnosis label (gradient boosting) | 0.723 | 0.723 |
| AUROC, trained on a 10% lab-tested sample | 0.776 | 0.771 |
| Hidden cases found in top 20%, diagnosis label | 44.4% | 43.8% |
| Hidden cases found in top 20%, 10% lab-tested sample | 51.4% | 51.8% |
| Hidden cases under 40 found, global → age-stratified ranking | 2.1% → 33.7% | 3.7% → 34.8% |

- A model trained on the diagnosis label under-predicts CKD risk about seven-fold (O:E 7.1).
- Lab-testing a random 10% of the development sample recovers about 70% of the gap between the diagnosis label and testing everyone (about 90% with a 25% sample); PU-learning corrections add nothing beyond it.
- The accurate model concentrates screening on adults 60 and over; ranking within age bands includes younger and uninsured adults at a cost in total cases found.
- A model trained on the diagnosis label finds fewer hidden cases than a simple count of risk factors (44% vs 49% in the top 20%).
- A risk-based (non-random) 10% laboratory sample works as well as a random one.
- Results hold in the post-pandemic 2021–2023 cycle and for albuminuria confirmed on a repeat urine sample (2009–2010).
- The model beats testing everyone with diabetes or hypertension at the same share tested, matches a rule that also adds age ≥ 60, and is most useful for choosing extra people to test beyond such a rule.

Figures are in [`results/figures`](results/figures); aggregate tables in [`results`](results).

## Pipeline

| Step | Script | What it does |
| --- | --- | --- |
| 1 | `01_build_cohort.py` | Downloads or reads NHANES XPT files, builds labels and features |
| 2 | `02_label_bias_pu.py` | Diagnosis vs PU (SCAR, SAR, two-part) vs lab-audit vs oracle; audit-size curve |
| 3 | `03_improve.py` | Logistic vs gradient boosting; global vs age-stratified screening; subgroups |
| 4 | `04_figures.py` | Table 1 and Figures 1–4 |
| 5 | `05_external_by_cycle.py` | External validation on each cycle 2009–2018 |
| 1b | `01b_build_2021.py` | Builds the August 2021 – August 2023 cohort (post-pandemic external test) |
| 6 | `06_extensions.py` | Guideline rules, risk-based (non-random) laboratory sample, survey-weighted metrics, net benefit, persistent CKD (2009–2010 repeat urine sample), 2021–2023 test |
| 7 | `07_simple_and_addon.py` | Count of risk factors; the model as an add-on to guideline-based testing |

## Reproduce

```bash
pip install -r requirements.txt

# main analysis: develop on 2001-2006, test on 2007-2008
python 01_build_cohort.py --raw-dir data/raw --out data/cohort                 # downloads XPT files if missing
python 02_label_bias_pu.py --cohort data/cohort --out results
python 03_improve.py      --cohort data/cohort --out results
python 04_figures.py      --cohort data/cohort --res results

# external validation: same models applied to 2009-2018
python 01_build_cohort.py --raw-dir data/raw --out data/cohort_ext --preset 2001-2018
python 03_improve.py      --cohort data/cohort_ext --out results --test-period external_test --tag ext_all
python 05_external_by_cycle.py --cohort data/cohort_ext --out results

# additional analyses (2021-2023 cycle, guideline rules, non-random sample, persistent CKD)
python 01b_build_2021.py
python 06_extensions.py
python 07_simple_and_addon.py
```

Each cycle needs 12 public NHANES files: `DEMO`, `BIOPRO` (`L40` in 2001–2004),
`ALB_CR` (`L16` in 2001–2004), `KIQ_U`, `BMX`, `BPX`, `BPQ`, `DIQ`, `MCQ`, `HIQ`, `HUQ`, `SMQ`,
from the [CDC NHANES site](https://wwwn.cdc.gov/nchs/nhanes/).

## Data

NHANES data are public from the National Center for Health Statistics. No participant-level
data are stored in this repository; only aggregate results.

## Limitations

CKD is defined from a single visit; awareness is self-reported; model metrics are unweighted;
the lab-audit sample is random, unlike testing in practice. See the manuscript for details.

## Contact

Zahra Bagheri (zra.bagherii@gmail.com)
