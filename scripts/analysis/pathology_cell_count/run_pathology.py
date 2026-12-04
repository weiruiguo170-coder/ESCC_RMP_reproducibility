from __future__ import annotations

import argparse
import ast
from datetime import datetime
import gzip
import hashlib
from itertools import combinations
import json
import logging
import math
from pathlib import Path
import platform
import os
import sys
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import scipy
from scipy.stats import t
import statsmodels
import statsmodels.api as sm

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "scripts"))
from _paths import INPUT_ROOT, OUTPUT_ROOT, data_path
PUBLISHED = REPO / "tissue_rna/round2"
PLAN = json.loads((HERE / "analysis_plan.json").read_text(encoding="utf-8-sig"))
THRESHOLDS = PLAN["thresholds"]
SIZES = PLAN["signature_sizes"]
STATE_CODES = PLAN["state_codes"]
STATES = list(STATE_CODES)
RMPS = [f"RMP_C{i:02d}" for i in range(1, 8)]
FOCUS = ["RMP_C04", "RMP_C06"]
KEY = ["patient_id", "normalized_primary_state", "ordered_state"]
SEP = "\t"
RAW = Path("GSE199654")
PRIMARY = "ORIGINAL_PATIENT_AWARE"
CHECK = "UNIFORM_WITHIN_PATIENT"
LOG = logging.getLogger("experiment_b")


def read(path):
    return pd.read_csv(path, sep=SEP)


def write(frame, path):
    frame.to_csv(path, sep=SEP, index=False, lineterminator="\n")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else sha_310(f)


def sha_310(file):
    digest = hashlib.sha256()
    for chunk in iter(lambda: file.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def configure_original(root, source):
    names = {
        "bh_fdr", "canonical", "collapse_duplicate_genes", "read_gse199654_all_epithelial",
        "build_metadata_outputs", "load_signatures", "signature_coverage", "cell_rank_scores",
        "score_and_aggregate", "build_blocked_permutations", "fixed_effect_fallback",
        "fit_trend", "permutation_pvalue",
    }
    archival = HERE / "original_phase_g0.py"
    nodes = ast.parse(archival.read_text(encoding="utf-8"), filename=str(archival)).body
    selected = [
        n for n in nodes if isinstance(n, (ast.Import, ast.ImportFrom))
        or (isinstance(n, ast.FunctionDef) and n.name in names)
    ]
    ns = {
        "DIRS": dict.fromkeys(["scores", "metadata", "coverage", "tables"], source),
        "RAW": root / RAW, "PHASE_D": REPO / "signatures",
        "STATE_ORDER": STATES, "STATE_CODE": STATE_CODES, "RMP_IDS": RMPS,
        "PRIMARY": ["RMP_C01", "RMP_C02", "RMP_C04", "RMP_C05", "RMP_C07"],
        "N_PERMUTATIONS": PLAN["permutations"],
    }
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(archival), "exec"), ns)
    if not names <= ns.keys():
        raise ValueError("Missing archival functions")
    return ns


def equal_rows(fresh, archived, keys, columns, float_columns=()):
    a = fresh.set_index(keys).sort_index()
    b = archived.set_index(keys).sort_index()
    pd.testing.assert_index_equal(a.index, b.index, check_names=True)
    for col in columns:
        if col in float_columns:
            np.testing.assert_allclose(a[col].to_numpy(dtype=np.float32), b[col].to_numpy(dtype=np.float32), rtol=0, atol=0)
        else:
            pd.testing.assert_series_equal(a[col], b[col], check_dtype=False)


def sample_audit(obs, patient_state, out, source):
    counts = (obs.groupby(KEY, observed=True)
              .agg(source_cells=("qc_pass", "size"), valid_cells=("qc_pass", "sum"),
                   source_samples=("sample_id", "nunique"),
                   source_sample_ids=("sample_id", lambda s: ",".join(sorted(set(s)))),
                   source_stage_labels=("stage", lambda s: ",".join(sorted(set(s)))))
              .reset_index())
    all_keys = pd.MultiIndex.from_product([sorted(obs.patient_id.unique()), STATES],
                                         names=KEY[:2]).to_frame(index=False)
    all_keys["ordered_state"] = all_keys.normalized_primary_state.map(STATE_CODES)
    grid = all_keys.merge(counts, how="left", on=KEY, validate="1:1")
    for col in ("source_cells", "valid_cells", "source_samples"):
        grid[col] = grid[col].fillna(0).astype(int)
    grid["qc_removed_cells"] = grid.source_cells - grid.valid_cells
    accepted = grid.valid_cells.gt(0)
    equal_rows(grid.loc[accepted].rename(columns={"valid_cells": "retained_cells"}),
               patient_state[patient_state.rmp_id.eq(RMPS[0]) & patient_state.signature_type.eq(SIZES[0])],
               KEY, ["retained_cells"])
    exclusions, patterns = [], []
    retained_rows, paired_rows = [], []
    for label, floor in THRESHOLDS.items():
        keep = grid.valid_cells.ge(max(floor, 1))
        grid[f"{label}_retained"] = keep
        grid[f"{label}_reason"] = np.select(
            [keep, grid.source_cells.eq(0), grid.valid_cells.eq(0)],
            ["RETAINED", "STATE_NOT_PRESENT_IN_SOURCE_MATRIX", "NO_CELLS_AFTER_ORIGINAL_QC"],
            default=f"FEWER_THAN_{floor}_VALID_CELLS",
        )
        dropped = grid.loc[~keep, KEY + ["source_cells", "valid_cells", "qc_removed_cells", "source_sample_ids"]].copy()
        dropped["threshold"] = label
        dropped["minimum_cells"] = floor
        dropped["was_in_M0"] = accepted.loc[dropped.index]
        dropped["reason"] = grid.loc[dropped.index, f"{label}_reason"]
        exclusions.append(dropped)
        kept = grid.loc[keep].copy()
        info = design_support(kept)
        for state in ["ALL", *STATES]:
            block = kept if state == "ALL" else kept[kept.normalized_primary_state.eq(state)]
            baseline = grid.loc[accepted] if state == "ALL" else grid.loc[accepted & grid.normalized_primary_state.eq(state)]
            retained_rows.append(dict(
                threshold=label, minimum_cells=floor, state=state, n_patients=block.patient_id.nunique(),
                n_patient_states=len(block), n_cells=int(block.valid_cells.sum()),
                patient_state_fraction_of_M0=len(block) / len(baseline),
                cell_fraction_of_M0=int(block.valid_cells.sum()) / int(baseline.valid_cells.sum()),
                **info,
            ))
        for patient, block in grid.groupby("patient_id", sort=False):
            pattern = block.loc[block[f"{label}_retained"], "normalized_primary_state"].tolist()
            patterns.append(dict(threshold=label, patient_id=patient, n_evaluable_states=len(pattern),
                                 states=",".join(pattern), n_cells=int(block.loc[block[f"{label}_retained"], "valid_cells"].sum())))
        for a, b in combinations(STATES, 2):
            wide = kept.pivot(index="patient_id", columns="normalized_primary_state", values="valid_cells")
            paired = wide.reindex(columns=[a, b]).dropna().index.tolist()
            paired_rows.append(dict(threshold=label, state_a=a, state_b=b, n_paired_patients=len(paired),
                                    patients=",".join(paired)))
        LOG.info("%s retained %s patients, %s observations, %s cells, %s multi-state patients, %s",
                 label, kept.patient_id.nunique(), len(kept), kept.valid_cells.sum(), info["n_multistate_patients"], info["design_status"])
    write(grid, out / "02_patient_state_cell_counts.tsv")
    write(pd.DataFrame(retained_rows), out / "03_threshold_sample_retention.tsv")
    write(pd.concat(exclusions, ignore_index=True), out / "04_excluded_patient_state_groups.tsv")
    write(pd.DataFrame(patterns), source / "patient_state_coverage_by_threshold.tsv")
    write(pd.DataFrame(paired_rows), source / "paired_state_support_by_threshold.tsv")
    return grid


def design_support(frame):
    sizes = frame.groupby("patient_id", observed=True).size()
    informative = frame[frame.patient_id.isin(sizes[sizes.ge(2)].index)]
    support = informative.groupby("normalized_primary_state", observed=True).patient_id.nunique().reindex(STATES, fill_value=0)
    pairs = set()
    for _, group in informative.groupby("patient_id", observed=True):
        pairs.update(combinations(sorted(group.ordered_state.unique()), 2))
    group_count = informative.patient_id.nunique()
    residual_df = len(informative) - group_count - 1
    reasons = []
    if support.min() < 2:
        reasons.append("FEWER_THAN_TWO_WITHIN_PATIENT_CONTRIBUTORS_IN_AT_LEAST_ONE_STATE")
    if len(pairs) < 2:
        reasons.append("STATES_NOT_CONNECTED_BY_PAIRED_OBSERVATIONS")
    if group_count < 3 or residual_df <= 0:
        reasons.append("INSUFFICIENT_WITHIN_PATIENT_DEGREES_OF_FREEDOM")
    return dict(design_status="NOT_EVALUABLE" if reasons else "EVALUABLE",
                design_reason=" | ".join(reasons),
                n_multistate_patients=group_count,
                n_informative_patient_states=len(informative),
                n_single_state_patients=int(sizes.eq(1).sum()),
                informative_non_tumor=int(support.iloc[0]),
                informative_dysplasia=int(support.iloc[1]),
                informative_tumor=int(support.iloc[2]),
                within_patient_residual_df=residual_df)


def within_patient_fit(y, x, groups):
    informative = pd.Series(groups).duplicated(keep=False).to_numpy()
    y, x, groups = y[informative], x[informative], groups[informative]
    indicators = pd.get_dummies(groups, dtype=float).to_numpy()
    df = indicators.shape[1] - 1
    model = sm.OLS(y, np.column_stack((x, indicators))).fit(
        cov_type="cluster", cov_kwds={"groups": groups, "use_correction": True}, use_t=True)
    if len(y) <= indicators.shape[1] + 1 or model.model.rank != indicators.shape[1] + 1:
        raise ValueError("Within-patient design matrix lacks full rank or residual degrees of freedom")
    slope, se = float(model.params[0]), float(model.bse[0])
    delta = float(t.ppf(0.975, df) * se)
    return dict(method="PATIENT_FIXED_EFFECT_CR1_T", slope=slope, se=se, ci_low=slope-delta,
                ci_high=slope+delta, p=float(model.pvalues[0]), converged=True,
                random_intercept_variance=np.nan, residual_variance=float(model.mse_resid), warnings="")


def fit_row(block, permutations, label, sig, program, analysis, orig, support=None):
    info = design_support(block) if support is None else support
    groups = block.patient_id.to_numpy(str)
    fit_n = len(block)
    fit_g = len(set(groups))
    base = dict(threshold=label, minimum_cells=THRESHOLDS[label], signature=sig, rmp_id=program,
                analysis=analysis, n_patients=fit_g, n_patient_states=fit_n,
                n_cells=int(block.retained_cells.sum()), **info)
    if info["design_status"] == "NOT_EVALUABLE":
        return dict(**base, model_status="NOT_EVALUABLE", direction="", model_method="", slope=np.nan,
                    standard_error=np.nan, CI_low=np.nan, CI_high=np.nan, model_P=np.nan,
                    permutation_P=np.nan, permutation_statistic_slope=np.nan, model_fit_ok=False,
                    mixed_model_converged=pd.NA, fit_n_patients=0, fit_n_patient_states=0,
                    informative_patient_count_for_slope=0, informative_observation_count_for_slope=0,
                    standard_error_reference="", random_intercept_variance=np.nan, residual_variance=np.nan,
                    model_warnings=info["design_reason"], permutations_used=0, permutation_seed=pd.NA)

    y = block.patient_state_score.to_numpy(float)
    x = block.ordered_state.to_numpy(float)
    fitting = orig["fit_trend"] if analysis == PRIMARY else within_patient_fit
    fit = fitting(y, x, groups)
    mixed = fit["method"] == "RANDOM_INTERCEPT_MIXED_MODEL_REML"
    baseline_fallback = analysis == PRIMARY and not mixed
    if analysis == CHECK:
        fit_g, fit_n = info["n_multistate_patients"], info["n_informative_patient_states"]
    effective_g = fit_g if mixed else info["n_multistate_patients"]
    effective_n = fit_n if mixed else info["n_informative_patient_states"]
    perm_stat, perm_p, n_perm = np.nan, np.nan, 0
    finite_fit = all(math.isfinite(fit[k]) for k in ("slope", "se", "ci_low", "ci_high", "p"))
    if permutations is not None and finite_fit:
        perm_stat, perm_p, draws = orig["permutation_pvalue"](y, x, groups, permutations, fit)
        n_perm = int(np.isfinite(draws).sum())
    warning = fit["warnings"]
    if not finite_fit:
        status = "NOT_EVALUABLE"
        warning = (warning + " | NONFINITE_FIT").strip(" |")
    elif baseline_fallback:
        status = "FITTED_FIXED_EFFECT_FALLBACK"
    elif warning:
        status = "FITTED_WITH_WARNING"
    else:
        status = "FITTED"
    slope = fit["slope"] if finite_fit else np.nan
    return dict(**base, model_status=status, direction=("INCREASE" if slope > 0 else "DECREASE" if slope < 0 else "ZERO") if finite_fit else "",
                model_method=fit["method"], slope=slope, standard_error=fit["se"] if finite_fit else np.nan,
                CI_low=fit["ci_low"] if finite_fit else np.nan, CI_high=fit["ci_high"] if finite_fit else np.nan,
                model_P=fit["p"] if finite_fit else np.nan, permutation_P=perm_p,
                permutation_statistic_slope=perm_stat, model_fit_ok=finite_fit,
                mixed_model_converged=fit["converged"] if analysis == PRIMARY else pd.NA,
                fit_n_patients=fit_g, fit_n_patient_states=fit_n, informative_patient_count_for_slope=effective_g,
                informative_observation_count_for_slope=effective_n,
                standard_error_reference=(f"CR1 patient-cluster t({fit_g - 1})" if analysis == CHECK else
                                          "Historical patient-cluster Wald normal" if baseline_fallback else "REML Wald normal"),
                random_intercept_variance=fit["random_intercept_variance"], residual_variance=fit["residual_variance"],
                model_warnings=warning, permutations_used=n_perm,
                permutation_seed=PLAN["permutation_seed_each_threshold"] if n_perm else pd.NA)


def fit_all(grid, patient_state, orig, out, source):
    results, lopo = [], []
    for label in THRESHOLDS:
        key = grid.loc[grid[f"{label}_retained"], KEY]
        support = design_support(key)
        perm = orig["build_blocked_permutations"](key, np.random.default_rng(PLAN["permutation_seed_each_threshold"]))
        for sig in SIZES:
            for program in RMPS:
                block = key.merge(patient_state.query("signature_type == @sig and rmp_id == @program"),
                                  on=KEY, how="left", validate="1:1", sort=False)
                if block.patient_state_score.isna().any():
                    raise ValueError(f"Unavailable score for {program} {sig}")
                for method in (PRIMARY, CHECK):
                    results.append(fit_row(block, perm, label, sig, program, method, orig, support))
                    if label == "M10" and program in FOCUS:
                        for patient in block.patient_id.unique():
                            kept = block.loc[block.patient_id.ne(patient)]
                            row = fit_row(kept, None, label, sig, program, method, orig)
                            row["omitted_patient"] = patient
                            row["omitted_states"] = ",".join(block.loc[block.patient_id.eq(patient), "normalized_primary_state"])
                            lopo.append(row)
    frame = pd.DataFrame(results)
    family_columns = ["analysis", "threshold", "signature"]
    frame["family_size_planned"] = len(RMPS)
    frame["family_tests_evaluable"] = frame.groupby(family_columns)["permutation_P"].transform("count")

    def bh_all_seven(p):
        return np.where(p.notna(), orig["bh_fdr"](p.fillna(1)), np.nan)

    frame["BH_q_all7"] = frame.groupby(family_columns)["permutation_P"].transform(bh_all_seven)
    frame["BH_family"] = frame[family_columns].agg("/".join, axis=1) + "/C01-C07"
    for sig in SIZES:
        file = "05_pathology_sensitivity_Top50.tsv" if sig == "TOP50" else "06_pathology_sensitivity_Top100.tsv"
        write(frame[frame.signature.eq(sig)], out / file)
    write(frame, source / "threshold_effects.tsv")
    lopo = pd.DataFrame(lopo)
    lopo = lopo.merge(frame.query("threshold == 'M10'")[["signature", "rmp_id", "analysis", "slope", "direction"]]
                      .rename(columns={"slope": "full_M10_slope", "direction": "full_M10_direction"}),
                      on=["signature", "rmp_id", "analysis"], how="left", validate="m:1")
    lopo["same_direction_as_full_M10"] = np.where(lopo.model_fit_ok, lopo.direction.eq(lopo.full_M10_direction), pd.NA)
    write(lopo, source / "M10_C04_C06_leave_one_patient_out.tsv")
    return frame, lopo


def compare_baseline(root, out, frame, orig):
    baseline = frame.query("threshold == 'M0' and analysis == @PRIMARY").copy()
    reference = read(data_path("S6_complete_pathology_family_sensitivity.tsv"))
    history = read(PUBLISHED / "baseline/archived_ordered_state_trends.tsv").rename(columns={"signature_type": "signature"})
    ref_cols = ["slope", "CI_low", "CI_high", "model_method", "permutation_P", "BH7_per_size", "n_patients", "n_patient_states", "model_warning"]
    old_cols = ["BH_FDR", "standard_error", "mixed_model_P", "model_converged", "tier"]
    keys = ["rmp_id", "signature"]
    baseline["historical_family"] = np.where(baseline.rmp_id.isin(orig["PRIMARY"]), "five_Tier1", "two_Tier2_exploratory")
    baseline["BH_q_historical"] = baseline.groupby(["signature", "historical_family"])["permutation_P"].transform(orig["bh_fdr"])
    both = baseline.merge(reference[keys+ref_cols], on=keys, validate="1:1", suffixes=("", "_reference"))
    both = both.merge(history[keys+old_cols].add_suffix("_archive").rename(columns={f"{c}_archive": c for c in keys}),
                      on=keys, validate="1:1")
    numeric_pairs = {
        "slope": "slope_reference", "standard_error": "standard_error_archive", "CI_low": "CI_low_reference",
        "CI_high": "CI_high_reference", "model_P": "mixed_model_P_archive",
        "permutation_P": "permutation_P_reference", "BH_q_all7": "BH7_per_size",
        "BH_q_historical": "BH_FDR_archive", "n_patients": "n_patients_reference",
        "n_patient_states": "n_patient_states_reference",
    }
    for current, old in numeric_pairs.items():
        both[f"{current}_abs_error"] = (both[current] - both[old]).abs()
        np.testing.assert_allclose(both[current], both[old], atol=1e-9, rtol=0, err_msg=current)
    both["method_matches_reference"] = both.model_method.eq(both.model_method_reference)
    both["mixed_convergence_matches_archive"] = both.mixed_model_converged.eq(both.model_converged_archive)
    both["warnings_match_reference"] = both.model_warnings.fillna("").eq(both.model_warning.fillna(""))
    if len(both) != 14 or not (both.method_matches_reference & both.mixed_convergence_matches_archive).all():
        raise ValueError("Baseline model and archive differ")
    both["reproduction_status"] = "PASS"
    write(both, out / "01_baseline_reproduction.tsv")
    LOG.info("M0 matched submitted slopes, CIs, permutation P values and all-7 BH q values for %s/14 models; max slope error %.3g",
             len(both), both.slope_abs_error.max())


def summarize(frame, lopo, out):
    f = frame[frame.rmp_id.isin(FOCUS)].copy()
    comparison = ["signature", "rmp_id", "analysis"]
    measure = ["slope", "CI_low", "CI_high", "BH_q_all7", "n_patients", "n_patient_states", "n_cells", "direction", "standard_error"]
    m0 = f[f.threshold.eq("M0")][comparison + measure].rename(columns={m: f"{m}_M0" for m in measure})
    f = f.merge(m0, on=comparison, validate="m:1")
    f["slope_delta_vs_M0"] = f.slope - f.slope_M0
    f["slope_ratio_vs_M0"] = f.slope / f.slope_M0
    f["standard_error_ratio_vs_M0"] = f.standard_error / f.standard_error_M0
    f["CI_width_ratio_vs_M0"] = (f.CI_high - f.CI_low) / (f.CI_high_M0 - f.CI_low_M0)
    f["direction_matches_M0"] = np.where(f.model_fit_ok, f.direction.eq(f.direction_M0), pd.NA)
    f["CI_excludes_zero"] = np.where(f.model_fit_ok, (f.CI_low > 0) | (f.CI_high < 0), pd.NA)
    f["BH_significant"] = np.where(f.model_fit_ok, f.BH_q_all7.lt(PLAN["FDR_alpha"]), pd.NA)
    f["BH_significant_M0"] = f.BH_q_all7_M0.lt(PLAN["FDR_alpha"])
    influence = (lopo.groupby(comparison)
                 .agg(n_LOPO_attempts=("omitted_patient", "size"), n_LOPO_evaluable=("model_fit_ok", "sum"),
                      LOPO_slope_min=("slope", "min"), LOPO_slope_max=("slope", "max"),
                      n_LOPO_same_direction=("same_direction_as_full_M10", lambda x: int(x.eq(True).sum())))
                 .reset_index())
    f = f.merge(influence.assign(threshold="M10"), on=comparison+["threshold"], how="left", validate="1:1")
    write(f, out / "07_C04_C06_robustness_summary.tsv")


def run(root, out):
    for name in ("source_data", "figures", "logs"):
        (out / name).mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(out / "logs/analysis.log", encoding="utf-8", mode="w")])
    source = out / "source_data"
    orig = configure_original(root, source)
    adata, obs = orig["read_gse199654_all_epithelial"]()
    with gzip.open(root / RAW / "GSE199654_scTDN_barcode_epithelial_cells.txt.gz", "rt") as f:
        next(f)
        barcode_records = [line.rstrip().split("\t", 1)[1] for line in f]
    with gzip.open(root / RAW / "GSE199654_scTDN_feature_epithelial_cells.txt.gz", "rt") as f:
        next(f)
        feature_records = [line.rstrip().split("\t", 1)[1] for line in f]
    with gzip.open(root / RAW / "GSE199654_scTDN_UMI_matrix_epithelial_cells.txt.gz", "rt") as f:
        matrix_barcodes = [x.removesuffix(".1") + "-1" if x.endswith(".1") else x for x in next(f).rstrip().split("\t")]
        matrix_features = [line.split("\t", 1)[0] for line in f]
    barcodes_match = barcode_records == matrix_barcodes
    features_match = feature_records == matrix_features
    if not (barcodes_match and features_match):
        raise ValueError("Deposited feature or barcode order differs from the UMI matrix")
    LOG.info("Loaded UMI matrix with %s cells and %s collapsed features. Companion records: %s barcode, %s feature. Matches: %s/%s",
             *adata.shape, len(barcode_records), len(feature_records), barcodes_match, features_match)
    signatures = orig["load_signatures"]()
    for program in RMPS:
        top50, top100 = (signatures[f"{program}_{size}"] for size in SIZES)
        if len(set(top50)) != 50 or len(set(top100)) != 100 or top50 != top100[:50]:
            raise ValueError(f"Invalid frozen ordered signatures: {program}")
    crosswalk, qc, _ = orig["build_metadata_outputs"](adata)
    old_crosswalk = read(PUBLISHED / "source_data/GSE199654_state_crosswalk.tsv")
    equal_rows(crosswalk, old_crosswalk, ["patient_id", "sample_id"],
               ["original_pathology_label", "normalized_primary_state", "number_of_epithelial_cells_before_QC",
                "number_of_epithelial_cells_after_QC"])
    orig["signature_coverage"](adata, signatures)
    cell, sample, patient_state = orig["score_and_aggregate"](adata, signatures)
    if not np.isfinite(cell[list(signatures)].to_numpy()).all():
        raise ValueError("Some QC-passing cells lack a finite frozen score")
    old_state = read(data_path("S6_patient_state_scores.tsv"))
    equal_rows(patient_state, old_state, KEY + ["rmp_id", "signature_type"],
               ["patient_state_score", "patient_state_mean_of_sample_medians", "samples_aggregated", "retained_cells"],
               ["patient_state_score", "patient_state_mean_of_sample_medians"])
    LOG.info("Verified %s sample mappings, %s QC-passing cell score rows and %s submitted patient-state score rows",
             len(qc), len(cell), len(patient_state))
    grid = sample_audit(obs, patient_state, out, source)
    results, lopo = fit_all(grid, patient_state, orig, out, source)
    compare_baseline(root, out, results, orig)
    summarize(results, lopo, out)
    inventory = dict(
        dataset="GSE199654", dataset_url="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE199654",
        status="ANALYSIS_COMPLETE", started_or_run_at_local=datetime.now().astimezone().isoformat(),
        authority_root=str(root), parameters=PLAN,
        versions=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                      scipy=scipy.__version__, statsmodels=statsmodels.__version__,
                      matplotlib=matplotlib.__version__, anndata=orig["ad"].__version__,
                      seaborn=orig["sns"].__version__),
        command=sys.argv,
        figures_source_data=["02_patient_state_cell_counts.tsv", "03_threshold_sample_retention.tsv", "source_data/threshold_effects.tsv"],
        audit=dict(raw_cells=int(adata.n_obs), matrix_features=int(adata.n_vars), source_samples=len(crosswalk),
                   barcode_companion_count=len(barcode_records), barcode_companion_raw_order_match=barcodes_match,
                   feature_companion_count=len(feature_records), feature_companion_raw_order_match=features_match,
                   post_QC_cells=len(cell), baseline_models_reproduced=14),
    )
    (out / "12_execution_manifest.json").write_text(json.dumps(inventory, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    LOG.info("Completed model fitting and baseline checks")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=INPUT_ROOT)
    p.add_argument("--out", type=Path, default=OUTPUT_ROOT / "round2/pathology")
    args = p.parse_args()
    run(args.root.resolve(), args.out.resolve())


if __name__ == "__main__":
    main()
