"""Run the frozen Phase E GSE199654 preprocessing only."""
import sys
from importlib import import_module

from shared import DATA, INPUT_ROOT, ROOT

sys.path.insert(0, str(ROOT / "scripts/analysis/external"))

if __name__ == "__main__":
    preprocessing = import_module("preprocess")
    preprocessing.RAW = INPUT_ROOT
    cohort, _, _ = preprocessing.read_gse199654()
    assert cohort.n_obs == 2046 and cohort.obs.patient_id.nunique() == 14
    DATA.parent.mkdir(parents=True, exist_ok=True)
    cohort.write_h5ad(DATA, compression=None)
