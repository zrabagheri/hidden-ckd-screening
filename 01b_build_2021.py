"""
Step 1b: build the NHANES August 2021 - August 2023 cohort (suffix L) with the same
definitions as 01_build_cohort.py. Differences from earlier cycles:
  * blood pressure is oscillometric only (BPXO_L);
  * the blood-pressure medication question is BPQ150 (BPQ050A before);
  * the healthcare-visits question is not asked in a comparable form, so it is left missing.
Output: data/cohort_2021.csv
"""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("b", HERE / "01_build_cohort.py")
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)

if __name__ == "__main__":
    b.FILES = [f for f in b.FILES if f != "BPX"] + ["BPXO"]
    raw = b.load_cycle("L", 2021, "external_2021", HERE / "data/raw", download=True)
    raw["BPQ050A"] = raw["BPQ150"]
    d = b.build_cohort(raw)
    d["cycle"] = "2021-2023"
    print(b.summary(d).to_string())
    d.to_csv(HERE / "data/cohort_2021.csv", index=False)
