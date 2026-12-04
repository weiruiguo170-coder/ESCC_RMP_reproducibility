import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import sys

from shared import COHORT, DATA, HIST, NEW_REAL_SEED, OUT, SOURCE, data_path, np, prepare_output, read, resolve_data, write
import anndata
from numba import njit
from scipy import sparse
from scipy.stats import rankdata


def extended_sets(target, b1, b2, seed, draws):
    groups = {}
    targets = set(target)
    for i, pair in enumerate(zip(b1, b2)):
        if i not in targets:
            groups.setdefault(pair, []).append(i)
    counts = {}
    for i in target:
        pair = (b1[i], b2[i])
        counts[pair] = counts.get(pair, 0) + 1
    k, initial, expansion, fallback = [], [], [], 0
    for loc, amount in sorted(counts.items()):
        order = sorted(groups, key=lambda v: (abs(v[0] - loc[0]) + abs(v[1] - loc[1]), v))
        all_genes = [gene for group in order for gene in groups[group]]
        pool = groups.get(loc, [])
        if len(pool) < amount:
            fallback += 1
            pool = []
            for group in order:
                pool.extend(groups[group])
                if len(pool) >= amount:
                    break
        assert len(pool) >= amount
        # Prefix lengths for the last full stratum in the legacy expansion.
        stops = {}
        length = 0
        for group in order:
            length += len(groups[group])
            stops[length] = True
        # Encode whole-stratum boundaries alongside the all-gene pool.
        expansion.append((all_genes, np.array([i in stops for i in range(1, length + 1)])))
        initial.append(pool)
        k.append(amount)
    lengths = np.array([len(p) for p in initial])
    packed = np.full((len(initial), lengths.max()), -1)
    for i, pool in enumerate(initial):
        packed[i, :len(pool)] = pool
    expanded = np.array([v for v, _ in expansion])
    boundaries = np.array([v for _, v in expansion])
    result = draw_with_boundaries(np.random.default_rng(seed), packed, expanded, boundaries, lengths,
                                  np.array(k), bool(fallback), len(b1), draws)
    return result, fallback


@njit(cache=True)
def draw_with_boundaries(rng, initial, expanded, boundaries, lengths, k, exclude, n_genes, draws):
    result = np.empty((draws, k.sum()), dtype=np.int32)
    marks = np.full(n_genes, -1)
    for draw in range(draws):
        pos = 0
        for i in range(len(k)):
            pool = initial[i]
            length = lengths[i]
            if exclude:
                free = 0
                for j in range(length):
                    free += marks[pool[j]] != draw
                if free < k[i]:
                    pool = expanded[i]
                    length = 0
                    free = 0
                    while length < len(pool):
                        free += marks[pool[length]] != draw
                        length += 1
                        if free >= k[i] and boundaries[i, length - 1]:
                            break
                    if free < k[i]:
                        raise ValueError("Insufficient matched pool")
            for j in range(k[i]):
                gene = pool[rng.integers(0, length)]
                while marks[gene] == draw:
                    gene = pool[rng.integers(0, length)]
                marks[gene] = draw
                result[draw, pos] = gene
                pos += 1
    return result


@njit(cache=True)
def rank_stat_fast(z_by_gene, sets):
    m = sets.shape[1]
    n = z_by_gene.shape[1]
    accum = np.empty(n)
    values = np.empty(len(sets))
    for i in range(len(sets)):
        accum[:] = z_by_gene[sets[i, 0]]
        for g in range(1, m):
            vec = z_by_gene[sets[i, g]]
            for c in range(n):
                accum[c] += vec[c]
        ss = 0.
        for c in range(n):
            ss += accum[c] * accum[c]
        values[i] = (ss - n * m) / (n * m * (m - 1))
    return values


def run_patient(pid, maximum):
    sys.path.insert(0, str(SOURCE))
    from coherence_engine import bins5, joint_matched_sets, stable_seed

    print(f"{datetime.now(timezone.utc).isoformat()} start {pid}", flush=True)
    flags = read(HIST / "patient_coherence_full.tsv").query("cohort == @COHORT and patient_id == @pid")
    assert len(flags) == 14 and flags.signature_key.is_unique
    data = anndata.read_h5ad(DATA)
    ids = data.obs.patient_id.astype(str)
    assert ids.nunique() == 14 and data.var_names.is_unique and data.obs_names.is_unique
    block = sparse.csr_matrix(data.X[ids.eq(pid).to_numpy()])
    assert np.all(block.data >= 0) and np.equal(block.data, np.floor(block.data)).all()
    original = block.shape[0]
    if original > 500:
        sub = np.random.default_rng(stable_seed(COHORT + pid))
        block = block[np.sort(sub.choice(original, 500, replace=False))]
    n = block.shape[0]
    tested = flags[flags.status.eq("EVALUABLE")]
    assert flags.n_cells_original.eq(original).all() and flags.n_cells_used.eq(n).all()
    if tested.empty:
        assert n < 20
        return pid
    lib = np.asarray(block.sum(axis=1)).ravel()
    det = np.asarray((block > 0).sum(axis=0)).ravel()
    factor = np.divide(1e4, lib, out=np.zeros(n, dtype=float), where=lib > 0)
    cp = np.log1p(block.multiply(factor[:, None]).toarray())
    eligible = (det >= 3) & (det / n >= .05) & (cp.std(axis=0) > 0)
    trimmed = cp[:, eligible]
    ranks = rankdata(trimmed, axis=0)
    centered = ranks - ranks.mean(axis=0)
    z = np.ascontiguousarray((centered / centered.std(axis=0)).T)
    b1, b2 = bins5(det[eligible] / n), bins5(trimmed.mean(axis=0))
    lookup = {g: j for j, g in enumerate(data.var_names[eligible])}
    all_names = set(data.var_names)
    membership = read(HIST / f"{COHORT}_{pid}_coherence_random_gene_sets.tsv.gz")
    archive = read(resolve_data("real_q_background_draws.tsv"),
                   usecols=["cohort", "patient_id", "signature_key", "method", "background", "draw", "statistic"])
    archive = archive.query("cohort == @COHORT and patient_id == @pid and method == 'RAW_RANK' and background == 'HIST'")
    packed = {}
    rows = []
    for record in tested.itertuples():
        sig = record.signature_key
        genes = data_path(f"{sig.split('_TOP')[0]}_signature_top{sig.split('_TOP')[1]}.txt").read_text(encoding="utf-8-sig").splitlines()
        target = np.array([lookup[g] for g in genes if g in lookup])
        m = len(target)
        assert sum(g in all_names for g in genes) == record.platform_genes
        assert m == record.effective_genes and m >= 10 and m >= .2 * record.platform_genes
        legacy_seed = stable_seed(COHORT + pid + "_" + sig)
        original_sets, old_fallback = joint_matched_sets(target, b1, b2, 1000, legacy_seed)
        expected = membership[membership.signature_key.eq(sig)].sort_values("replicate")
        assert expected.replicate.tolist() == list(range(1, 1001))
        expected = np.array([[lookup[g] for g in names.split(";")] for names in expected.genes])
        np.testing.assert_array_equal(original_sets, expected, err_msg=f"{pid}/{sig}")
        obs = rank_stat_fast(z, target[None, :]).item()
        legacy = rank_stat_fast(z, original_sets)
        archived = archive[archive.signature_key.eq(sig)].sort_values("draw")
        assert archived.draw.tolist() == list(range(1, 1001))
        np.testing.assert_allclose(legacy, archived.statistic, atol=2e-12, rtol=0)
        np.testing.assert_array_equal(legacy >= obs - 1e-12, archived.statistic >= obs - 1e-12)
        key = int(hashlib.sha256(f"{COHORT}/{pid}/{sig}".encode()).hexdigest()[:8], 16)
        seed = [NEW_REAL_SEED, key]
        add, fallback = extended_sets(target, b1, b2, seed, maximum - 1000)
        assert old_fallback == fallback == record.neighbor_expansion_strata
        probe = add[:min(1000, len(add))]
        if len(probe):
            assert np.all(np.diff(np.sort(probe, axis=1), axis=1) != 0)
            assert not np.isin(probe, target).any()
        # The unchanged legacy statistic in vectorized NumPy for an independent spot check.
        if len(probe):
            test = probe[:12]
            sums = z.T[:, test].sum(axis=-1, dtype=np.float64)
            direct = ((sums**2).sum(axis=0) - n*m) / (n*m*(m-1))
            np.testing.assert_allclose(rank_stat_fast(z, test), direct, atol=2e-12, rtol=0)
        draws = np.concatenate([legacy, rank_stat_fast(z, add)])
        assert np.isfinite(draws).all()
        packed[sig] = draws
        rows.append(dict(patient_id=pid, signature_key=sig, observed=obs,
                         baseline_max_null_delta=np.max(np.abs(legacy - archived.statistic)),
                         legacy_seed=legacy_seed, extension_seed_key=key, fallback=fallback))
    np.savez(OUT / f"source_data/real_{pid}_B{maximum}.npz", **packed)
    write(rows, OUT / f"source_data/real_{pid}_B{maximum}_audit.tsv")
    print(f"{datetime.now(timezone.utc).isoformat()} complete {pid}", flush=True)
    return pid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--maximum", type=int, default=100000, choices=[1000, 10000, 100000])
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    prepare_output()
    flags = read(HIST / "patient_coherence_full.tsv").query("cohort == @COHORT")
    patients = sorted(flags.patient_id.unique())
    jobs = [p for p in patients if not args.resume or not
            (OUT / f"source_data/real_{p}_B{args.maximum}_audit.tsv").is_file()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for job in as_completed([pool.submit(run_patient, p, args.maximum) for p in jobs]):
            job.result()


if __name__ == "__main__":
    main()
