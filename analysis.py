"""Tumor-only signed protein coherence and conditional matched-set inference."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
from pathlib import Path

import numba as nb
import numpy as np
import pandas as pd
from scipy.stats import beta, rankdata
from threadpoolctl import threadpool_limits

from os import environ
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from _paths import INPUT_ROOT, OUTPUT_ROOT, data_path

OUT = Path(environ.get("ESCC_R2_C_OUTPUT", OUTPUT_ROOT / "round2/proteomics"))
LIU = INPUT_ROOT / "Liu2021"
ZHAO = INPUT_ROOT / "Zhao2024"
CFG = json.loads((HERE / "analysis_config.json").read_text(encoding="utf-8"))
SIGNATURES = ROOT / "signatures"
PNAMES = [f"C{i:02d}" for i in range(1, 8)]
SIZES = CFG["signature_sizes"]
N_DRAWS = CFG["null_draws"]


def sha(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
        return digest.hexdigest()


def write(data, name):
    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data)
    compression = {"method": "gzip", "mtime": 0} if name.endswith(".gz") else None
    data.to_csv(OUT / name, sep="\t", index=False, na_rep="NA", compression=compression)


def frozen_signatures():
    signatures = {}
    for k in SIZES:
        for p in PNAMES:
            filename = f"RMP_{p}_signature_top{k}.txt"
            local = SIGNATURES / filename
            genes = local.read_text(encoding="utf-8-sig").split()
            assert len(genes) == len(set(genes)) == k
            if k == 100:
                assert genes[:50] == signatures[50, p]
            signatures[k, p] = genes
    return signatures


def load_cohort(name, audit):
    path = (LIU / "processed_protein_matrix_author_supdata1.tsv.gz" if name == "Liu"
            else ZHAO / "protein.tsv.gz")
    raw = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    all_cols = audit[name]["sample_columns"]
    tumors = [c for c in all_cols if c.endswith("T")]
    assert len(set(tumors)) == len(tumors)
    assert set(c[:-1] for c in tumors) == set(audit[name]["patients"])
    acc, gene = raw.columns[:2]
    assert raw[acc].is_unique and raw[acc].ne("").all()
    raw[gene] = raw[gene].str.strip().str.upper()
    x = raw[all_cols].replace("", np.nan).apply(pd.to_numeric, errors="raise")
    assert not np.isinf(x.to_numpy()).any() and x[tumors].notna().any(axis=0).all()
    if name == "Zhao":
        assert not x.le(0).any().any()
        # Historical Zhao rule collapses duplicate accessions on the ratios before log2.
    good = raw[gene].str.fullmatch(r"[A-Z0-9_.-]+") & raw[gene].str.contains(r"[A-Z]")
    values = x.loc[good, tumors]
    grouped = values.groupby(raw.loc[good, gene]).median()
    if name == "Zhao":
        grouped = np.log2(grouped)
    grouped.index.name = "gene"
    accessions = raw.loc[good].groupby(gene)[acc].agg(lambda u: "|".join(sorted(u)))
    n_acc = raw.loc[good].groupby(gene)[acc].size()
    source_name = "Shantou Central Hospital" if name == "Liu" else "Zhao study cohort"
    samples = []
    for c in all_cols:
        samples.append(dict(cohort=name, record_type="sample", sample=c, patient_id=c[:-1],
                            tissue="tumor" if c.endswith("T") else "adjacent",
                            detected_n=x[c].notna().sum(), total_n=len(x),
                            detection=x[c].notna().mean(), source=source_name))
    reasons = []
    for idx in raw.index[~good]:
        sym = raw.at[idx, gene]
        reason = "blank" if not sym else ("Excel date" if "00:00:00" in sym else "ambiguous symbol")
        reasons.append(dict(cohort=name, record_type="excluded_source_row", gene=sym,
                            accessions=raw.at[idx, acc], exclusion=reason))
    if name == "Liu":
        groups = pd.read_csv(OUT / "liu_published_tmt_plex.tsv", sep="\t").set_index("sample").tmt_plex
        assert set(groups.index) == set(all_cols)
        for sample in samples:
            sample["tmt_plex"] = groups[sample["sample"]]
    return grouped, accessions, n_acc, samples, reasons


def features(frame):
    return pd.DataFrame({"mean": frame.mean(axis=1), "sd": frame.std(axis=1, ddof=1),
                         "detection": frame.notna().mean(axis=1)})


def eligible(feat, detection):
    return feat.detection.ge(detection) & feat.sd.gt(CFG["minimum_sd_log2"])


def make_audit(audit, data, signatures):
    rows, qc, mapping = [], [], []
    for cohort, (frame, accessions, n_acc, samples, excluded) in data.items():
        feat = features(frame)
        n = frame.shape[1]
        ec = eligible(feat, CFG["primary"]["detection"])
        strict = eligible(feat, CFG["strict_detection"])
        relevant = dict(cohort=cohort)
        records = [
            ("matrix", "PASS", f"{audit[cohort]['rows']} accessions, {2*n} separate tissue-abundance columns, numeric cells and missing mask verified against publisher workbook"),
            ("patient_and_tissue", "PASS", f"{n} unique clinical individuals, each with one tumor and one adjacent column, no repeated tumor columns"),
            ("normalization", "PASS", audit[cohort].get("description") or "Publisher relative ratios, log2 after existing accession-to-gene median collapse"),
            ("accession_to_gene", "PASS", f"{len(frame)} unambiguous source gene labels, {int((n_acc>1).sum())} multi-accession genes collapsed, {len(excluded)} uninterpretable source symbols excluded"),
            ("tumor_QC", "PASS", f"{int(ec.sum())} and {int(strict.sum())} eligible proteins at 70% and 90% detection, respectively; {math.ceil(n*.7)} paired observations required"),
            ("batch", "PASS" if cohort == "Liu" else "NOT_AVAILABLE",
             "25 author-reported plexes. Fig. 1e groups joined through unique same-tissue Fig. S3a abundance fingerprints, all 248 columns mapped."
             if cohort == "Liu" else "12 author-reported TMT plexes. No verified sample-to-plex join found in Zhao sources."),
            ("composition", "NOT_AVAILABLE" if cohort == "Liu" else "EXPLORATORY",
             "No validated sample-linked purity or composition was verified for this matrix." if cohort == "Liu"
             else "Publisher's RNA-derived ESTIMATE scores are available for 57 tumor samples. Separate subset and adjustment only."),
        ]
        rows.extend({**relevant, "check": item, "status": state, "evidence": info}
                    for item, state, info in records)
        qc.extend(samples)
        qc.extend(excluded)
        for g, f in feat.iterrows():
            qc.append(dict(**relevant, record_type="protein", gene=g, accessions=accessions[g],
                           accession_n=n_acc[g], detected_n=round(n*f.detection), total_n=n,
                           detection=f.detection, missing_fraction=1-f.detection,
                           mean_log2=f["mean"], sd_log2=f.sd, eligible_70=ec[g], eligible_90=strict[g]))
        for (k, p), genes in signatures.items():
            for rank, g in enumerate(genes, 1):
                mapped = g in accessions
                mapping.append(dict(**relevant, size=k, program=p, rank=rank, gene=g, mapped=mapped,
                                    accessions=accessions.get(g, ""), accession_n=n_acc.get(g, 0),
                                    detection=feat.detection.get(g, np.nan),
                                    eligible_70=bool(ec.get(g, False)), eligible_90=bool(strict.get(g, False))))
    write(rows, "01_proteomic_data_admission_audit.tsv")
    write(qc, "02_sample_and_protein_QC.tsv")
    write(mapping, "03_frozen_signature_protein_mapping.tsv")


def pack_id(i, j, universe):
    lo, hi = np.minimum(i, j).astype("int64"), np.maximum(i, j).astype("int64")
    return lo * (2*universe-lo-1)//2 + hi-lo-1


@nb.njit
def weighted_rank_one(x, order, weights, other, restrict, dst):
    """Average ranks in the repeated-patient multiset for one protein."""
    left, cumul = 0, 0.
    while left < len(order):
        first = order[left]
        if np.isnan(x[first]):
            break
        right, count = left + 1, weights[first]
        if restrict and np.isnan(other[first]):
            count = 0
        while right < len(order) and x[order[right]] == x[first]:
            j = order[right]
            if not restrict or not np.isnan(other[j]):
                count += weights[j]
            right += 1
        mid = cumul + (count + 1) / 2
        for k in range(left, right):
            dst[order[k]] = mid
        cumul += count
        left = right


@nb.njit
def calculate_pair(x, y, xo, yo, weights, xr, yr, min_obs, method, same_mask, result_ranks_x, result_ranks_y):
    if method and not same_mask:
        weighted_rank_one(x, xo, weights, y, True, result_ranks_x)
        weighted_rank_one(y, yo, weights, x, True, result_ranks_y)
        xr, yr = result_ranks_x, result_ranks_y
    total, sx, sy, sxx, syy, sxy = 0, 0., 0., 0., 0., 0.
    for patient in range(len(weights)):
        w = weights[patient]
        if w == 0 or np.isnan(x[patient]) or np.isnan(y[patient]):
            continue
        a, b = xr[patient], yr[patient]
        total += w
        sx += w*a
        sy += w*b
        sxx += w*a*a
        syy += w*b*b
        sxy += w*a*b
    if total < min_obs:
        return np.nan
    vx, vy = sxx-sx*sx/total, syy-sy*sy/total
    if vx <= 1e-10 or vy <= 1e-10:
        return np.nan
    return min(1., max(-1., (sxy-sx*sy/total)/np.sqrt(vx*vy)))


@nb.njit(parallel=True)
def calc_edges(x, order, mask_ids, weights, rank, ei, ej, min_obs, method):
    result = np.empty(len(ei), dtype=np.float32)
    for edge in nb.prange(len(ei)):
        i, j = ei[edge], ej[edge]
        tmpx, tmpy = np.empty(x.shape[1]), np.empty(x.shape[1])
        result[edge] = calculate_pair(x[i], x[j], order[i], order[j], weights, rank[i], rank[j],
                                      min_obs, method, mask_ids[i] == mask_ids[j], tmpx, tmpy)
    return result


@nb.njit(parallel=True)
def calc_bootstrap(x, order, mask_ids, samples, ei, ej, pair_ids, minimum, method):
    # pair_ids[0] holds the signature and the remaining rows hold whole matched sets.
    output = np.empty((len(samples), len(pair_ids)), dtype=np.float64)
    for boot in nb.prange(len(samples)):
        w = samples[boot]
        ranks = np.empty(x.shape, dtype=np.float64)
        for i in range(len(x)):
            weighted_rank_one(x[i], order[i], w, x[i], False, ranks[i])
        correlations = np.empty(len(ei), dtype=np.float64)
        tmpx, tmpy = np.empty(x.shape[1]), np.empty(x.shape[1])
        for e in range(len(ei)):
            i, j = ei[e], ej[e]
            correlations[e] = calculate_pair(x[i], x[j], order[i], order[j], w, ranks[i], ranks[j],
                                             minimum, method, mask_ids[i] == mask_ids[j], tmpx, tmpy)
        for set_id in range(len(pair_ids)):
            count, total = 0, 0.
            for e in pair_ids[set_id]:
                r = correlations[e]
                if np.isfinite(r):
                    count += 1
                    total += r
            output[boot, set_id] = total/count if count else np.nan
    return output


@nb.njit
def draw_slots(pools, counts, offsets, batch, seed):
    # Reuse the partial shuffle in reverse order to restore each pool after a draw.
    np.random.seed(seed)
    out = np.empty((batch, offsets[-1]), dtype=np.int32)
    for row in range(batch):
        for s in range(len(pools)):
            pool, k = pools[s], counts[s]
            swapped = np.empty(k, dtype=np.int32)
            for j in range(k):
                pick = np.random.randint(j, len(pool))
                swapped[j] = pick
                pool[j], pool[pick] = pool[pick], pool[j]
                out[row, offsets[s]+j] = pool[j]
            for j in range(k-1, -1, -1):
                pick = swapped[j]
                pool[j], pool[pick] = pool[pick], pool[j]
    return out


@nb.njit
def draw_nearest(pools, slot_order, universe_size, batch, seed):
    np.random.seed(seed)
    out = np.full((batch, len(pools)), -1, dtype=np.int32)
    used = np.zeros(universe_size, dtype=np.bool_)
    for row in range(batch):
        for s in slot_order:
            pool = pools[s]
            chosen = -1
            # Draw uniformly from each slot's currently unused candidate list.
            for _ in range(12):
                candidate = pool[np.random.randint(len(pool))]
                if not used[candidate]:
                    chosen = candidate
                    break
            if chosen < 0:
                n_available = 0
                for candidate in pool:
                    if not used[candidate]:
                        n_available += 1
                        if n_available == 1 or np.random.randint(n_available) == 0:
                            chosen = candidate
            if chosen < 0:
                break
            out[row, s] = chosen
            used[chosen] = True
        for candidate in out[row]:
            if candidate >= 0:
                used[candidate] = False
    return out


def nearest_pools(obs, strata, features_scaled, neighbours):
    candidates = nb.typed.List()
    all_ix = np.arange(len(strata))
    candidate_sizes = []
    for i in obs:
        pool = all_ix[(strata//9 == strata[i]//9) & ~np.isin(all_ix, obs)]
        differences = features_scaled[pool, :3]-features_scaled[i, :3]
        order = np.argsort((differences**2).sum(axis=1), kind="stable")[:neighbours]
        nearest = np.ascontiguousarray(pool[order].astype("int32"))
        candidates.append(nearest)
        candidate_sizes.append(len(nearest))
    return candidates, np.argsort(candidate_sizes, kind="stable").astype("int32")


def bh(pvalues):
    p = np.nan_to_num(np.asarray(pvalues, dtype=float), nan=1.)
    order = np.argsort(p)
    q = np.empty(len(p))
    q[order] = np.minimum(1., np.minimum.accumulate((p[order]*len(p)/np.arange(1, len(p)+1))[::-1])[::-1])
    return q


def measure_matrices(x):
    # Integer observations fit uint8 here (largest cohort 124).
    mask = np.isfinite(x).astype("float32")
    overlap = (mask @ mask.T).astype("uint8")
    mask_ids = np.unique(np.packbits(mask.astype(bool), axis=1), axis=0, return_inverse=True)[1]
    return overlap, np.ascontiguousarray(mask_ids)


def calibration_sets(obs, strata, feat, overlap, minimum, seed, neighbours=0, feature_tolerance=None):
    features_scaled = (feat-feat.mean(axis=0))/feat.std(axis=0, ddof=1)
    features_scaled = np.nan_to_num(features_scaled)
    target = features_scaled[obs].mean(axis=0)
    x, y = np.triu_indices(len(obs), 1)
    obs_n = overlap[obs[x], obs[y]]
    obs_fraction = np.mean(obs_n >= minimum)
    obs_mean_n = obs_n.mean()
    pools = nb.typed.List()
    counts, labels = [], []
    for label in np.unique(strata[obs]):
        ix = np.flatnonzero(strata == label)
        pool = np.ascontiguousarray(ix[~np.isin(ix, obs)].astype(np.int32))
        count = int(np.sum(strata[obs] == label))
        if not neighbours and len(pool) < count:
            return None, dict(reason=f"stratum {label} has {len(pool)} candidates for {count} slots")
        pools.append(pool)
        counts.append(count)
        labels.append(int(label))
    counts = np.asarray(counts)
    offsets = np.r_[0, counts.cumsum()]
    if neighbours:
        near, slot_order = nearest_pools(obs, strata, features_scaled, neighbours)
        if min(map(len, near)) == 0:
            return None, dict(reason="A detection stratum has no background candidates")
    if feature_tolerance is None:
        feature_tolerance = CFG["draw_feature_mean_smd_tolerance"]
    rng = np.random.default_rng(seed)
    accepted, attempted, tally = [], 0, 0
    while tally < N_DRAWS and attempted < CFG["max_attempts_per_signature"]:
        batch = min(512, CFG["max_attempts_per_signature"]-attempted)
        batch_seed = int(rng.integers(2**32))
        if neighbours:
            candidates = draw_nearest(near, slot_order, len(strata), batch, batch_seed)
            candidates = candidates[np.all(candidates >= 0, axis=1)]
        else:
            candidates = draw_slots(pools, counts, offsets, batch, batch_seed)
        largest_diff = np.abs(features_scaled[candidates].mean(axis=1)-target).max(axis=1)
        candidates = candidates[largest_diff <= feature_tolerance]
        pair_n = overlap[candidates[:, x], candidates[:, y]]
        enough = pair_n >= minimum
        prop = enough.mean(axis=1)
        mean_n = pair_n.mean(axis=1)
        largest_diff = np.abs(features_scaled[candidates].mean(axis=1)-target).max(axis=1)
        keep = ((enough.sum(axis=1) > 0)
                & (np.abs(prop-obs_fraction) <= CFG["draw_pair_fraction_tolerance"]+1e-12)
                & (np.abs(mean_n-obs_mean_n) <= CFG["draw_mean_overlap_fraction_tolerance"]*int(overlap.diagonal().max())))
        accepted.append(candidates[keep])
        attempted += batch
        tally += keep.sum()
    info = dict(attempted=attempted, passed_draw_filters=int(tally), obs_pair_fraction=obs_fraction,
                obs_mean_overlap=obs_mean_n, conditioned_strata=len(counts), min_candidate_pool=min(map(len, pools)),
                min_pool_per_slot=min(len(pool)/count for pool, count in zip(pools, counts)),
                total_candidate_proteins=sum(map(len, pools)),
                strata_candidate_sizes="|".join(f"{label}:{count}/{len(pool)}"
                                                for label, count, pool in zip(labels, counts, pools)))
    if neighbours:
        info.update(min_slot_candidates=min(map(len, near)),
                    union_local_candidates=len(np.unique(np.concatenate(list(near)))))
    if tally < N_DRAWS:
        return None, {**info, "reason": "Fewer than 10,000 coverage- and feature-matched sets"}
    return np.vstack(accepted)[:N_DRAWS], info


class Setting:
    def __init__(self, frame, detection, method, measurement_frame=None):
        self.frame = frame
        self.feat_all = features(frame)
        self.feat = self.feat_all.loc[eligible(self.feat_all, detection)].copy()
        if measurement_frame is not None:
            assert frame.index.equals(measurement_frame.index)
            assert frame.columns.equals(measurement_frame.columns)
            # Residuals have means near machine zero. Match on measurement
            # covariates from the corresponding unadjusted tumor profiles.
            self.feat = features(measurement_frame).loc[self.feat.index]
        self.feat["log_sd"] = np.log(self.feat.sd)
        self.feat["missing_fraction"] = 1-self.feat.detection
        self.feat = self.feat[["mean", "log_sd", "detection", "missing_fraction"]]
        self.x = np.ascontiguousarray(frame.loc[self.feat.index].to_numpy())
        self.order = np.ascontiguousarray(np.argsort(self.x, axis=1).astype("int32"))
        self.rank = np.ascontiguousarray(rankdata(self.x, axis=1, nan_policy="omit")) if method == "spearman" else self.x
        self.method = int(method == "spearman")
        self.n = self.x.shape[1]
        self.minimum = math.ceil(CFG["pair_patient_fraction"]*self.n)
        self.ng = len(self.x)
        self.overlap, self.mask_ids = measure_matrices(self.x)
        self.weights = np.ones(self.n, dtype="int32")
        d = np.searchsorted(CFG["detection_bin_starts"], self.feat.detection, side="right") - 1
        quantiles = CFG["mean_and_log_sd_quantile_cuts"]
        a = np.searchsorted(self.feat["mean"].quantile(quantiles), self.feat["mean"], side="right")
        b = np.searchsorted(self.feat.log_sd.quantile(quantiles), self.feat.log_sd, side="right")
        self.strata = d*9+a*3+b
        self.cache = np.full(self.ng*(self.ng-1)//2, -2, dtype="float32")

    def corrs(self, i, j):
        ids = pack_id(i, j, self.ng)
        known = self.cache[ids]
        unseen = (known == -2) & (self.overlap[i, j] >= self.minimum)
        if unseen.any():
            keys, where = np.unique(ids[unseen], return_index=True)
            ui, uj = i[unseen][where], j[unseen][where]
            self.cache[keys] = calc_edges(self.x, self.order, self.mask_ids, self.weights, self.rank,
                                          ui, uj, self.minimum, self.method)
            known[unseen] = self.cache[ids[unseen]]
        known[known == -2] = np.nan
        return known

    def bootstrap(self, obs, draws, exact_null, seed):
        rng = np.random.default_rng(seed)
        panel = rng.choice(N_DRAWS, CFG["bootstrap_background_sets"], replace=False)
        counts = rng.multinomial(self.n, np.repeat(1/self.n, self.n), CFG["bootstrap_draws"]).astype("int32")
        sets = np.vstack((obs, draws[panel]))
        selected, ref = np.unique(sets, return_inverse=True)
        inverse = ref.reshape(sets.shape)
        x, y = np.triu_indices(len(obs), 1)
        l, r = inverse[:, x], inverse[:, y]
        edge = pack_id(l, r, len(selected))
        _, first, inv = np.unique(edge, return_index=True, return_inverse=True)
        abundance = np.ascontiguousarray(self.x[selected])
        order = np.ascontiguousarray(self.order[selected])
        mask_ids = self.mask_ids[selected]
        stats = calc_bootstrap(abundance, order, mask_ids, counts, l.ravel()[first],
                               r.ravel()[first], inv.reshape(edge.shape), self.minimum, self.method)
        mid = len(panel)//2
        backgrounds = stats[:, 1:]
        assert np.isfinite(stats).all()
        # Control variate: add the panel-estimated change to the 10,000-set point null.
        panel_0 = exact_null[panel]
        diff = backgrounds-panel_0
        obs_boot = stats[:, 0]
        return (obs_boot, exact_null.mean()+diff.mean(axis=1),
                exact_null.mean()+diff[:, :mid].mean(axis=1),
                exact_null.mean()+diff[:, mid:].mean(axis=1), panel, counts)


def residuals(frame, estimate):
    ix = estimate.index
    x = frame.loc[:, ix].copy()
    predictors = estimate[["ImmuneScore", "StromalScore"]]
    scaled = (predictors-predictors.mean())/predictors.std()
    design = np.c_[np.ones(len(ix)), scaled]
    for gene, row in x.iterrows():
        y = row.to_numpy().copy()
        detected = np.isfinite(y)
        if detected.sum() <= design.shape[1]:
            x.loc[gene] = np.nan
        else:
            z = design[detected]
            y[detected] -= z @ np.linalg.lstsq(z, y[detected], rcond=None)[0]
            x.loc[gene] = y
    return x


def analyze_setting(cohort, setting_name, setting, signatures, seed, outputs, with_bootstrap):
    stats, balances, pairs, nulls, boots = outputs
    for k in SIZES:
        family = []
        for p in PNAMES:
            result = analyze_signature(cohort, setting_name, setting, k, p, signatures[k, p],
                                       seed, balances, pairs, nulls, boots, with_bootstrap)
            family.append(result)
        correct_family(family)
        stats.extend(family)
        print(cohort, setting_name, k, [(r["program"], round(r.get("Q_protein", np.nan), 4),
                                         round(r.get("q", np.nan), 5), r["status"]) for r in family], flush=True)


def correct_family(family):
    qs = bh([r.get("p", np.nan) for r in family])
    q_lo = bh([r.get("mc_p_low", np.nan) for r in family])
    q_hi = bh([r.get("mc_p_high", np.nan) for r in family])
    for r, q, lo, hi in zip(family, qs, q_lo, q_hi):
        if r["status"] == "PASS":
            r["q"] = q
            r["mc_q_low_diagnostic"], r["mc_q_high_diagnostic"] = lo, hi
            r["supported"] = bool(q < CFG["fdr_alpha"] and r["Q_protein"] > 0)


def analyze_signature(cohort, setting_name, s, k, p, genes, seed, balances, pairs, nulls, boots, with_bootstrap):
    label = dict(cohort=cohort, setting=setting_name, size=k, program=p)
    positions = s.feat.index.get_indexer(genes)
    obs = positions[positions >= 0].astype("int32")
    m = len(obs)
    definition = dict(**label, patients=s.n, signature_genes=k, mapped_proteins=sum(g in s.frame.index for g in genes),
                      eligible_proteins=m, coverage=m/k, universe_n=s.ng, pair_min_n=s.minimum, seed=seed)
    result = {**definition, "status": "NOT_TESTABLE"}
    if m < CFG["minimum_signature_proteins"]:
        result["reason"] = "Too few eligible proteins"
        return result
    x, y = np.triu_indices(m, 1)
    n_pair = s.overlap[obs[x], obs[y]]
    observed = s.corrs(obs[x], obs[y])
    valid = np.isfinite(observed)
    if setting_name == "standard":
        pairs.extend(dict(**label, gene_i=s.feat.index[i], gene_j=s.feat.index[j], paired_patients=n,
                          eligible=bool(v), spearman=coef)
                     for i, j, n, v, coef in zip(obs[x], obs[y], n_pair, valid, observed))
    if not valid.any():
        result["reason"] = "No valid protein pairs"
        return result
    c_obs = float(observed[valid].mean(dtype="float64"))
    result.update(total_pairs=len(x), valid_pairs=int(valid.sum()), invalid_pairs=int((~valid).sum()),
                  min_pair_patients=int(n_pair[valid].min()), mean_pair_patients=float(n_pair[valid].mean()),
                  max_pair_patients=int(n_pair[valid].max()), C_observed=c_obs,
                  positive_pairs=int((observed > 0).sum()), negative_pairs=int((observed < 0).sum()))
    task_seed = seed + 1000*k + int(p[1:])
    draws, meta = calibration_sets(obs, s.strata, s.feat.to_numpy(), s.overlap, s.minimum, task_seed,
                                   CFG["matching_nearest_candidates"])
    if draws is None:
        balances.append({**label, **meta, "status": "FAIL"})
        result.update(status="MATCH_FAILED", reason=meta["reason"])
        return result
    sample_features = s.feat.to_numpy()
    obs_features = sample_features[obs].mean(axis=0)
    null_features = sample_features[draws].mean(axis=1)
    ensemble_diff = null_features.mean(axis=0)-obs_features
    feature_sd = sample_features.std(axis=0, ddof=1)
    smd = np.divide(ensemble_diff, feature_sd, out=np.zeros_like(ensemble_diff), where=feature_sd>0)
    summaries = np.empty((N_DRAWS, 3))
    for start in range(0, N_DRAWS, 384):
        stop = min(start+384, N_DRAWS)
        di, dj = draws[start:stop, x], draws[start:stop, y]
        counts = s.overlap[di, dj]
        corr = s.corrs(di, dj)
        good = np.isfinite(corr)
        summaries[start:stop, 0] = np.nansum(corr, axis=1, dtype="float64")/good.sum(axis=1)
        summaries[start:stop, 1] = good.sum(axis=1)
        summaries[start:stop, 2] = counts.mean(axis=1)
    unique_sets = len(np.unique(np.sort(draws, axis=1), axis=0))
    null = summaries[:, 0]
    passed = (np.isfinite(null).all()
              and np.abs(smd).max() <= CFG["ensemble_max_abs_smd"]
              and np.abs(summaries[:, 1]/len(x)-valid.mean()).max() <= CFG["draw_pair_fraction_tolerance"]+1e-12)
    balance = dict(**label, **meta, status="PASS" if passed else "FAIL", draws=len(draws),
                   distinct_draws=unique_sets, observed_valid_pair_fraction=valid.mean(),
                   null_valid_pair_fraction_mean=summaries[:, 1].mean()/len(x),
                   null_valid_pair_fraction_min=summaries[:, 1].min()/len(x),
                   null_valid_pair_fraction_max=summaries[:, 1].max()/len(x),
                   null_mean_overlap=summaries[:, 2].mean(), max_abs_smd=np.abs(smd).max())
    for j, field in enumerate(s.feat.columns):
        balance.update({f"{field}_obs": obs_features[j], f"{field}_null": null_features[:, j].mean(),
                        f"{field}_smd": smd[j]})
    balances.append(balance)
    if not passed:
        result.update(status="MATCH_FAILED", reason="Post-match balance gate failed")
        return result
    more_extreme = int((null >= c_obs).sum())
    low = beta.ppf(.025, more_extreme, N_DRAWS-more_extreme+1) if more_extreme else 0.
    high = beta.ppf(.975, more_extreme+1, N_DRAWS-more_extreme) if more_extreme < N_DRAWS else 1.
    q_protein = c_obs-null.mean()
    result.update(status="PASS", null_draws=N_DRAWS, distinct_draws=unique_sets, null_exceedances=more_extreme,
                  null_mean=null.mean(), null_sd=null.std(ddof=1), Q_protein=q_protein,
                  null_lo=np.quantile(null, .025), null_hi=np.quantile(null, .975),
                  p=(1+more_extreme)/(N_DRAWS+1), mc_resolution=1/(N_DRAWS+1),
                  mc_p_low=low, mc_p_high=high, null_mean_mcse=null.std(ddof=1)/np.sqrt(N_DRAWS))
    nulls.append(pd.DataFrame({**label, "draw": np.arange(1, len(null)+1), "mean_corr": null,
                              "valid_pairs": summaries[:, 1].astype(int), "mean_overlap": summaries[:, 2]}))
    if with_bootstrap:
        observed_boot, bg, bg_a, bg_b, panel, counts = s.bootstrap(obs, draws, null, CFG["bootstrap_seed"]+k)
        q_boot = observed_boot-bg
        lo, hi = np.quantile(q_boot, [.025, .975])
        a = np.quantile(observed_boot-bg_a, [.025, .975])
        b = np.quantile(observed_boot-bg_b, [.025, .975])
        result.update(ci_low=lo, ci_high=hi, bootstrap_draws=len(q_boot),
                      bootstrap_null_panel_size=len(panel),
                      bootstrap_panel_half_ci_max_abs_gap=np.max(np.abs(a-b)),
                      bootstrap_unique_patients_median=np.median((counts > 0).sum(axis=1)))
        boots.append(pd.DataFrame({**label, "bootstrap": np.arange(1, len(q_boot)+1), "C_boot": observed_boot,
                                  "null_boot": bg, "Q_boot": q_boot, "null_boot_half_A": bg_a,
                                  "null_boot_half_B": bg_b,
                                  "unique_patients": (counts > 0).sum(axis=1)}))
        label_key = f"{cohort}_{setting_name}_Top{k}_{p}"
        pd.DataFrame({"draw": panel+1, "proteins": ["|".join(s.feat.index[row]) for row in draws[panel]]}
                     ).to_csv(OUT / "bootstrap_panels" / f"{label_key}.tsv", sep="\t", index=False)
    return result


def summarize_prior(stats):
    base = pd.read_csv(data_path("S7_proteomic_contrasts.tsv"), sep="\t")
    base = base.loc[base.framework.eq("raw_paired_difference")].copy()
    base["program"] = base["RMP"].str.removeprefix("RMP_")
    base["size"] = base.signature.str.removeprefix("Top").astype(int)
    prior = base[["program", "size", "N_pairs", "mapped_genes", "Cohens_dz", "dz_CI_low",
                  "dz_CI_high", "matched_null_FDR"]]
    merged = stats.loc[(stats.cohort == "Liu") & (stats.setting == "standard")].merge(prior,
                              validate="one_to_one", on=["program", "size"])
    write(merged, "09_contrast_vs_coherence.tsv")


def center_plex(frame):
    plex = pd.read_csv(OUT / "liu_published_tmt_plex.tsv", sep="\t").set_index("sample").tmt_plex
    transposed = frame.T
    return (transposed-transposed.groupby(plex.loc[transposed.index]).transform("mean")).T


def analyze_adjusted(cohort, name, residual_frame, measurements, signatures, outputs):
    spec = Setting(residual_frame, .70, "spearman", measurement_frame=measurements)
    analyze_setting(cohort, name, spec, signatures, CFG["seed"], outputs, False)


def zhao_estimates():
    return pd.read_csv(OUT / "zhao_published_estimate.tsv", sep="\t", index_col="ID")


def refresh_adjusted():
    audit = json.loads((OUT / "workbook_checks.json").read_text(encoding="utf-8"))
    signatures = frozen_signatures()
    stats, balances, _, nulls, boots = outputs = ([], [], [], [], [])
    liu = load_cohort("Liu", audit)[0]
    analyze_adjusted("Liu", "plex_centered", center_plex(liu), liu, signatures, outputs)
    zhao = load_cohort("Zhao", audit)[0]
    composition = zhao_estimates()
    paired = zhao.loc[:, composition.index]
    analyze_adjusted("Zhao", "estimate_adjusted", residuals(zhao, composition),
                     paired, signatures, outputs)
    previous = pd.read_csv(OUT / "08_sensitivity_analysis.tsv", sep="\t")
    for name, frame in [("standard", zhao), ("estimate_subset", paired)]:
        needs_extension = previous.query("cohort == 'Zhao' and setting == @name and status == 'MATCH_FAILED'")
        if needs_extension.empty:
            continue
        spec = Setting(frame, .70, "spearman")
        for row in needs_extension.itertuples():
            repaired = analyze_signature("Zhao", name, spec, row.size, row.program,
                                         signatures[row.size, row.program], CFG["seed"],
                                         balances, [], nulls, boots, name == "standard")
            stats.append(repaired)
            print("Expanded Zhao matching", name, row.size, row.program, repaired["status"], flush=True)
        del spec
    keys = ["cohort", "setting", "size", "program"]
    refreshed_keys = pd.MultiIndex.from_frame(pd.DataFrame(stats)[keys])
    replacements = [("08_sensitivity_analysis.tsv", pd.DataFrame(stats)),
                    ("04_matched_null_balance.tsv", pd.DataFrame(balances)),
                    ("matched_null_draws.tsv.gz", pd.concat(nulls, ignore_index=True))]
    if boots:
        replacements.append(("patient_bootstrap_draws.tsv.gz", pd.concat(boots, ignore_index=True)))
    for name, correction in replacements:
        previous = pd.read_csv(OUT / name, sep="\t")
        replace = previous.loc[~pd.MultiIndex.from_frame(previous[keys]).isin(refreshed_keys)]
        output = pd.concat([replace, correction], ignore_index=True)
        order = previous[["cohort", "setting"]].drop_duplicates().copy()
        order["order"] = np.arange(len(order))
        output = output.merge(order, validate="many_to_one", on=["cohort", "setting"])
        output = output.sort_values(["order", "size", "program"], kind="stable").drop(columns="order")
        if name == "08_sensitivity_analysis.tsv":
            families = []
            for _, group in output.groupby(keys[:-1], sort=False):
                rows = group.to_dict("records")
                correct_family(rows)
                families.extend(rows)
            output = pd.DataFrame(families)
        write(output, name)


def run(with_bootstrap=True):
    audit = json.loads((OUT / "workbook_checks.json").read_text(encoding="utf-8"))
    signatures = frozen_signatures()
    data = {name: load_cohort(name, audit) for name in ("Liu", "Zhao")}
    make_audit(audit, data, signatures)
    (OUT / "bootstrap_panels").mkdir(exist_ok=True)
    stats, balances, pairs, nulls, boots = outputs = ([], [], [], [], [])
    for cohort in ("Liu", "Zhao"):
        tumor = data[cohort][0]
        standard = Setting(tumor, CFG["primary"]["detection"], "spearman")
        analyze_setting(cohort, "standard", standard, signatures, CFG["seed"], outputs, with_bootstrap)
        if cohort == "Liu":
            analyze_setting(cohort, "alternate_seed", standard, signatures, CFG["alternate_seed"], outputs, False)
            del standard
            for name, detect, method in (("pearson", .70, "pearson"), ("detection90", .90, "spearman")):
                spec = Setting(tumor, detect, method)
                analyze_setting(cohort, name, spec, signatures, CFG["seed"], outputs, False)
                del spec
            analyze_adjusted(cohort, "plex_centered", center_plex(tumor), tumor, signatures, outputs)
        else:
            del standard
            composition = zhao_estimates()
            paired = tumor.loc[:, composition.index]
            spec = Setting(paired, .70, "spearman")
            analyze_setting(cohort, "estimate_subset", spec, signatures, CFG["seed"], outputs, False)
            del spec
            analyze_adjusted(cohort, "estimate_adjusted", residuals(tumor, composition),
                             paired, signatures, outputs)
    stats = pd.DataFrame(stats)
    write(balances, "04_matched_null_balance.tsv")
    standard_primary = stats.loc[(stats.cohort == "Liu") & (stats.setting == "standard")]
    for k, number in [(50, "05"), (100, "06")]:
        write(standard_primary.loc[standard_primary["size"].eq(k)], f"{number}_protein_coherence_Top{k}.tsv")
    write(pairs, "07_protein_pairwise_correlations.tsv")
    write(stats, "08_sensitivity_analysis.tsv")
    summarize_prior(stats)
    write(pd.concat(nulls, ignore_index=True), "matched_null_draws.tsv.gz")
    if boots:
        write(pd.concat(boots, ignore_index=True), "patient_bootstrap_draws.tsv.gz")
    env = {p: importlib.metadata.version(p) for p in ["numpy", "pandas", "numba", "scipy", "threadpoolctl", "matplotlib"]}
    (OUT / "runtime.json").write_text(json.dumps(dict(python=platform.python_version(),
                  platform=platform.platform(), packages=env, numba_threads=nb.get_num_threads()), indent=2),
                  encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-bootstrap", action="store_true", help="Diagnostic point-estimate run")
    parser.add_argument("--refresh-adjusted", action="store_true",
                        help="Recompute plex and composition sensitivity rows in an existing run")
    args = parser.parse_args()
    nb.set_num_threads(min(12, nb.get_num_threads()))
    with threadpool_limits(limits=8):
        if args.refresh_adjusted:
            refresh_adjusted()
        else:
            run(not args.skip_bootstrap)
