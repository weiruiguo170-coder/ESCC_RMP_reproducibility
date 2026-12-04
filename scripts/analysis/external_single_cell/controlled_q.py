"""Frozen count generation and matched-background functions for the Round 2 simulation."""
from dataclasses import dataclass

import numpy as np

from simulation_common import load_counts, signatures

SEED = 2026111825


GENES = 12


DRAWS = 199


SCENARIOS = ["GAMMA_EXOGENOUS", "LOGNORMAL_EXOGENOUS", "LOGNORMAL_ENDOGENOUS"]


PROGRAMS = ["NULL_1", "NULL_2", "NULL_3", "NULL_HIGH", "WEAK_BROAD", "BROAD", "FOCAL"]


PREVALENCE = np.array([0, 0, 0, 0, 1, .85, .30])


ACTIVE_RHO = np.array([0, 0, 0, 0, .10, .30, .80])


GAMMA_SHAPE = 3


LOG_SD = .65


CORE = len(PROGRAMS) * GENES


BG_START = CORE + 6 * GENES


TARGET = np.arange(CORE).reshape(len(PROGRAMS), GENES)


@dataclass
class Calibration:
    means: np.ndarray
    cells: np.ndarray
    depths: list
    median_lib: float


def calibrate(audit):
    x, names, patient = load_counts(audit, "GSE199654")
    members = {g for values in signatures(audit).values() for g in values}
    eligible = np.array([g in members for g in names])
    lib = np.asarray(x[:, ~eligible].sum(axis=1)).ravel().astype(float)
    med = np.median(lib)
    n = len(lib)
    rates = np.asarray(x[:, eligible].multiply((med / lib)[:, None]).sum(axis=0)).ravel() / n
    template = np.quantile(rates, np.linspace(.15, .90, GENES))
    assert (template > 0).all()
    # Ascending counts put the four unevaluable sample sizes first.
    order = sorted(set(patient), key=lambda p: (patient.eq(p).sum(), p))
    pools = [lib[patient.eq(p)] for p in order]
    counts = np.array([len(pool) for pool in pools])
    assert sum(counts < 20) == 4 and len(counts) == 14
    return Calibration(template, counts, pools, med)


def generate(random, cal, mechanism, pid, truth, depth_multiplier=1):
    """Independent patients, gene templates set before looking at any methods."""
    n = cal.cells[pid]
    exposure = random.choice(cal.depths[pid], size=n, replace=True)
    gaussian = mechanism != "GAMMA_EXOGENOUS"
    scales = np.ones(CORE + 12 * GENES)
    scales[TARGET[3]] = 3
    scales[BG_START:] = 3
    if gaussian:
        g = random.standard_normal(size=(n, len(scales)))
        shared = random.standard_normal(size=(n, len(PROGRAMS)))
        shape = np.log1p(truth * np.expm1(LOG_SD**2)) / LOG_SD**2
        g[:, :CORE] = (np.sqrt(1 - shape)[None, :, None] * g[:, :CORE].reshape(n, -1, GENES)
                       + np.sqrt(shape)[None, :, None] * shared[:, :, None]).reshape(n, CORE)
        latent = np.exp(LOG_SD * g - .5 * LOG_SD**2)
        if mechanism == "LOGNORMAL_ENDOGENOUS":
            exposure = exposure * np.exp(.65 * shared[:, 5] - .5 * .65**2)
    else:
        latent = random.gamma(GAMMA_SHAPE, 1 / GAMMA_SHAPE, size=(n, len(scales)))
        for program, rho in enumerate(truth):
            if rho:
                common = random.gamma(GAMMA_SHAPE * rho, 1 / GAMMA_SHAPE, size=(n, 1))
                individual = random.gamma(GAMMA_SHAPE * (1 - rho), 1 / GAMMA_SHAPE, size=(n, GENES))
                latent[:, TARGET[program]] = common + individual
    exposure = exposure * depth_multiplier
    means = np.tile(cal.means, len(scales) // GENES) * scales
    counts = random.poisson(exposure[:, None] / cal.median_lib * means * latent)
    return counts, exposure


def matched_sets(random):
    low = CORE + random.integers(0, 6, (DRAWS, GENES)) * GENES + np.arange(GENES)
    high = BG_START + random.integers(0, 6, (DRAWS, GENES)) * GENES + np.arange(GENES)
    # Other than the elevated-expression null, all sets share the low profile reference.
    return np.stack([high if program == 3 else low for program in range(len(PROGRAMS))])
