import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from types import SimpleNamespace

from shared import NEW_SIM_SEED, OUT, baseline, calibration_input, np, pd, prepare_output, read, write
from numba import njit

import controlled_q as sim
from simulation_common import composition, mean_edges, rank_expression, rng

KEYS = ["mechanism", "world", "patient_slot", "program"]
SIZES = [199, 999, 1000, 10000, 100000]
ARCHIVE = None
CALIBRATION = None


@njit(cache=True)
def background_stats(matrix, sets):
    values = np.empty(len(sets))
    for draw in range(len(sets)):
        picked = sets[draw]
        total = 0.
        finite = 0
        for a in range(11):
            for b in range(a + 1, 12):
                edge = matrix[picked[a], picked[b]]
                if np.isfinite(edge):
                    total += edge
                    finite += 1
        values[draw] = total / finite if finite >= 53 else np.nan
    return values


def init():
    global ARCHIVE, CALIBRATION
    source = SimpleNamespace(source=calibration_input)
    CALIBRATION = sim.calibrate(source)
    tails = read(baseline("simulated_patient_tails.tsv.gz")).query("method == 'RAW_RANK'")
    ARCHIVE = tails.set_index(KEYS).sort_index()


def one_batch(s, start, stop, maximum):
    mechanism = sim.SCENARIOS[s]
    sizes = [b for b in SIZES if b <= maximum]
    rows, truth_rows = [], []
    slots = np.flatnonzero(CALIBRATION.cells >= 20)
    genes = np.arange(sim.GENES)
    for world in range(start, stop):
        world_rng = rng(sim.SEED, s, world, 0)
        active = world_rng.random((14, len(sim.PROGRAMS))) < sim.PREVALENCE[None, :]
        truth = active * sim.ACTIVE_RHO[None, :]
        priority = np.lexsort((world_rng.random(len(slots)), -truth[slots, 5]))
        removed = set(slots[priority[:3]])
        for slot in range(14):
            for p, program in enumerate(sim.PROGRAMS):
                truth_rows.append(dict(mechanism=mechanism, world=world, patient_slot=slot,
                                       program=program, cells=CALIBRATION.cells[slot], latent_rho=truth[slot, p]))
        for slot in slots:
            gen = rng(sim.SEED, s, world, int(slot) + 1)
            counts, depth = sim.generate(gen, CALIBRATION, mechanism, slot, truth[slot])
            original = sim.matched_sets(gen)
            extra = rng(2026111834, s, world, int(slot))
            low800 = sim.CORE + extra.integers(0, 6, (800, sim.GENES)) * sim.GENES + genes
            high800 = sim.BG_START + extra.integers(0, 6, (800, sim.GENES)) * sim.GENES + genes
            rank, _ = rank_expression(counts, depth)
            corr = composition(rank)
            observed, obs_coverage = mean_edges(corr, sim.TARGET)
            nulls = []
            for i, (key, prefix, extension, offset) in enumerate([
                    (0, original[0], low800, sim.CORE), (3, original[3], high800, sim.BG_START)]):
                old_sets = np.concatenate([prefix, extension])
                old, cov = mean_edges(corr, old_sets)
                old[cov < .8] = np.nan
                new_rng = rng(NEW_SIM_SEED, s, world, int(slot), i)
                new_sets = new_rng.integers(0, 6, (maximum - 999, sim.GENES), dtype=np.int16)
                new_sets *= sim.GENES
                new_sets += (genes + offset).astype(np.int16)
                added = background_stats(corr, new_sets)
                if len(added):
                    sample, coverage = mean_edges(corr, new_sets[:6])
                    np.testing.assert_allclose(added[:6], np.where(coverage >= .8, sample, np.nan),
                                               rtol=0, atol=2e-14)
                nulls.append(np.concatenate([old, added]))
            reference = ARCHIVE.loc[(mechanism, world, slot), :].loc[sim.PROGRAMS]
            assert np.array_equal(reference.latent_rho.to_numpy(), truth[slot])
            for idx, program in enumerate(sim.PROGRAMS):
                null = nulls[int(idx == 3)]
                finite = np.isfinite(null)
                ready = (obs_coverage[idx] >= .8) and (finite[:199].mean() >= .8)
                old_mean = np.nanmean(null[:199]) if ready else np.nan
                ref = reference.loc[program]
                assert (slot in removed) == ref.active_case_removed
                np.testing.assert_allclose(observed[idx] - old_mean, ref.relative_q, rtol=0, atol=2e-11)
                exceed = null >= observed[idx] - 1e-12
                row = dict(mechanism=mechanism, world=world, patient_slot=slot, program=program,
                           method="RAW_RANK", cells=CALIBRATION.cells[slot], latent_rho=truth[slot, idx],
                           active_case_removed=slot in removed, observed=observed[idx],
                           frozen_q=observed[idx] - old_mean)
                for b in sizes:
                    n = int(finite[:b].sum())
                    k = int(exceed[:b].sum())
                    row[f"finite_{b}"] = n
                    row[f"b_{b}"] = k
                    row[f"p_{b}"] = (k + 1) / (n + 1) if ready and n >= .8*b else np.nan
                    if b in (199, 999):
                        assert n == ref[f"finite_draws{b}"]
                        np.testing.assert_allclose(row[f"p_{b}"], ref[f"patient_p{b}"], rtol=0, atol=2e-15)
                rows.append(row)
    print(f"{datetime.now(timezone.utc).isoformat()} {mechanism} worlds {start}–{stop - 1} verified", flush=True)
    return rows, truth_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--maximum", type=int, default=100000, choices=[10000, 100000])
    args = parser.parse_args()
    prepare_output()
    truth, patients = [], []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init) as pool:
        jobs = [pool.submit(one_batch, s, start, start + 10, args.maximum) for s in range(3)
                for start in range(0, 160, 10)]
        for job in as_completed(jobs):
            new_p, new_t = job.result()
            patients.extend(new_p)
            truth.extend(new_t)
    source_truth = read(baseline("controlled_truth.tsv.gz")).sort_values(KEYS).reset_index(drop=True)
    computed = pd.DataFrame(truth).sort_values(KEYS).reset_index(drop=True)
    pd.testing.assert_frame_equal(computed[source_truth.columns], source_truth, check_dtype=False)
    assert len(patients) == 33600
    write(pd.DataFrame(patients).sort_values(KEYS), OUT / f"source_data/simulation_patient_tails_B{args.maximum}.tsv.gz")
    write(computed, OUT / "source_data/simulation_verified_truth.tsv.gz")


if __name__ == "__main__":
    main()
