import argparse

from shared import ALPHA, COHORT, HIST, OUT, PROGRAMS, THRESHOLDS, baseline
from shared import cp_limits, decision, holm, np, pc, pd, read, write
from statsmodels.stats.proportion import proportion_confint

REFERENCE = "cohort == @COHORT and method == 'RAW_RANK' and background == 'HIST'"
NAMES = {2: "repeated", 8: "majority"}
BS = (1000, 10000, 100000)


def summarize_real(maximum):
    audits = pd.concat([read(p) for p in sorted((OUT / "source_data").glob(f"real_*_B{maximum}_audit.tsv"))])
    audit = audits.set_index(["patient_id", "signature_key"], verify_integrity=True)
    assert len(audit) == 140
    archive = read(baseline("real_patient_measurements.tsv")).query(REFERENCE).set_index(
        ["patient_id", "signature_key"], verify_integrity=True)
    old_claims = read(baseline("real_Q_claims_by_spec.tsv")).query(REFERENCE).set_index("signature_key")
    flags = read(HIST / "patient_coherence_full.tsv").query("cohort == @COHORT")
    assert len(flags) == 196
    programs = []
    baseline_rows = []
    for pid, group in flags.groupby("patient_id"):
        if group.status.eq("EVALUABLE").any():
            with np.load(OUT / f"source_data/real_{pid}_B{maximum}.npz") as handle:
                packed = dict(handle)
        else:
            packed = {}
        for f in group.itertuples(index=False):
            sig = f.signature_key
            program, size = sig.split("_TOP")
            initial = dict(cohort=COHORT, specification="RAW_RANK/HIST", patient_id=pid, program=program[-3:],
                           signature_size=int(size), n_cells_enrolled=f.n_cells_original,
                           n_cells_used=f.n_cells_used, effective_genes=f.effective_genes,
                           platform_genes=f.platform_genes, status=f.status, signature_key=sig)
            key = (pid, sig)
            analyzable = f.status == "EVALUABLE"
            for B in (b for b in BS if b <= maximum):
                row = dict(initial, B_requested=B, B_actual=0, patient_P_for_PC=1.,
                           tail_ci_simultaneous_low=1., tail_ci_simultaneous_high=1.)
                if analyzable:
                    vals = packed[sig][:B]
                    info, prior = audit.loc[key], archive.loc[key]
                    obs = info.observed
                    assert len(vals) == B and np.isfinite(vals).all()
                    np.testing.assert_allclose(obs, prior.target_corr, atol=2e-12, rtol=0)
                    b = int(np.count_nonzero(vals >= obs - 1e-12))
                    p = (1 + b) / (B + 1)
                    mean = vals.mean()
                    marginal = cp_limits(b, B, .05)
                    simultaneous = cp_limits(b, B, .05 / len(audit))
                    row.update(B_actual=len(vals), b=b, P_floor=1/(B+1), P_patient=p,
                               patient_P_for_PC=p, observed_Q_statistic=obs,
                               null_mean=mean, null_sd=vals.std(ddof=1), null_P025=np.quantile(vals, .025),
                               null_P975=np.quantile(vals, .975), Q_effect_frozen=prior.relative_q,
                               Q_effect_S4_frozen=f.effect, Q_effect_recentered=obs-mean,
                               Q_effect_recentered_minus_frozen=obs-mean-prior.relative_q,
                               tail_mc_se=np.sqrt((b/B)*(1-b/B)/B),
                               tail_ci_marginal_low=float(marginal[0]), tail_ci_marginal_high=float(marginal[1]),
                               tail_ci_simultaneous_low=float(simultaneous[0]),
                               tail_ci_simultaneous_high=float(simultaneous[1]),
                               original_sampler_seed=int(info.legacy_seed), extension_seed_key=int(info.extension_seed_key),
                               fallback_strata=int(info.fallback))
                    if B == 1000:
                        expected_b = int(round(prior.patient_p * 1001 - 1))
                        np.testing.assert_equal(b, expected_b, err_msg=str(key))
                        for field, old in [(obs, prior.target_corr), (mean, prior.background_corr),
                                           (obs-mean, prior.relative_q)]:
                            np.testing.assert_allclose(field, old, rtol=0, atol=2e-12)
                        baseline_rows.append(dict(unit="patient", signature_key=sig, patient_id=pid,
                            baseline_metric="patient_P", old=prior.patient_p, reproduced=p, delta=p-prior.patient_p,
                            b_archived=expected_b, b_reproduced=b, original_draw_count=1000,
                            absolute_observed_delta=abs(obs-prior.target_corr),
                            absolute_null_mean_delta=abs(mean-prior.background_corr),
                            maximum_absolute_null_draw_delta=info.baseline_max_null_delta,
                            ordered_gene_sets_match=True, status="MATCH"))
                elif B == 1000:
                    assert key not in archive.index
                    baseline_rows.append(dict(unit="patient", signature_key=sig, patient_id=pid,
                        baseline_metric="P_for_PC", old=1., reproduced=1., delta=0., original_draw_count=0,
                        status="MATCH_NOT_EVALUABLE_LT20_CELLS"))
                programs.append(row)
    patients = pd.DataFrame(programs).sort_values(["signature_size", "program", "patient_id", "B_requested"])
    write(patients, OUT / "02_patient_level_Q_P_values.tsv")
    comparisons = []
    for (B, size), group in patients.groupby(["B_requested", "signature_size"]):
        identifiers = [f"RMP_{p}_TOP{size}" for p in PROGRAMS]
        counts = group.groupby("program").B_actual.agg(["size", "min", "max"])
        assert counts["size"].eq(14).all() and counts["max"].eq(B).all()
        p = lambda col: group.pivot(index="program", columns="patient_id", values=col).loc[PROGRAMS].to_numpy()
        # NA here preserves the eligibility count. The pc() routine inserts 1.
        patient_p = p("P_patient")
        low = np.where(np.isfinite(patient_p), p("tail_ci_simultaneous_low"), np.nan)
        high = np.where(np.isfinite(patient_p), p("tail_ci_simultaneous_high"), np.nan)
        assert (np.isfinite(patient_p).sum(axis=1) == 10).all()
        for u in THRESHOLDS:
            raw = pc(patient_p, u)
            adjusted = holm(raw)
            lo = holm(pc(low, u))
            hi = holm(pc(high, u))
            floor = 7*(15-u)/(B+1)
            for j, sig in enumerate(identifiers):
                old = old_claims.loc[sig]
                old_adjusted = old[f"holm_{NAMES[u]}"]
                old_raw = old[f"p_{NAMES[u]}"]
                current = decision(adjusted[j], u, B)
                old_status = decision(old_adjusted, u, 1000)
                assert { "SUPPORTED":"SUPPORTED_WITHIN_SCOPE", "NOT_SUPPORTED":"NOT_ESTABLISHED",
                         "NOT_EVALUABLE":"NOT_EVALUABLE" }[old_status] == old[f"state_{NAMES[u]}"]
                if B == 1000:
                    for metric, expected, calculated in [
                            ("raw_P", old_raw, raw[j]), ("Holm_P", old_adjusted, adjusted[j])]:
                        np.testing.assert_allclose(calculated, expected, rtol=0, atol=2e-14)
                        baseline_rows.append(dict(unit=f"PC{u}", signature_key=sig, baseline_metric=metric,
                            old=expected, reproduced=calculated, delta=calculated-expected, original_draw_count=B,
                            status="MATCH"))
                limiting_p = np.sort(np.nan_to_num(patient_p[j], nan=1.))[u-1]
                pivot_ids = group[group.program.eq(PROGRAMS[j]) &
                                  group.patient_P_for_PC.eq(limiting_p)].patient_id
                comparisons.append(dict(cohort=COHORT, specification="RAW_RANK/HIST", program=PROGRAMS[j],
                    signature_size=size, signature_key=sig, B=B, n_enrolled=14, n_evaluable=10, u=u,
                    family_size=7, alpha=ALPHA, u_th_patient_p=limiting_p, u_th_exceedances=round(limiting_p*(B+1)-1),
                    patients_at_limiting_p=",".join(pivot_ids), raw_P=raw[j], Holm_P=adjusted[j],
                    mc_joint_95_Holm_low=lo[j], mc_joint_95_Holm_high=hi[j],
                    mc_relation_to_alpha="BELOW" if hi[j] <= ALPHA else "ABOVE" if lo[j] > ALPHA else "STRADDLES",
                    first_step_Holm_floor=floor, at_Holm_floor=np.isclose(adjusted[j], floor, atol=1e-14, rtol=0),
                    patient_P_floor=1/(B+1), raw_PC_floor=(15-u)/(B+1), status=current,
                    old_Holm_P=old_adjusted, old_status=old_status, delta_Holm_P=adjusted[j]-old_adjusted,
                    status_changed_from_old=current != old_status, n_nominal_patient_p_le05=(patient_p[j] <= .05).sum(),
                    frozen_mean_Q=old.Q_effect, frozen_mean_Q_CI_low=old.CI_low, frozen_mean_Q_CI_high=old.CI_high,
                    frozen_mean_Q_BH=old.matched_q))
    comparisons = pd.DataFrame(comparisons).sort_values(["signature_size", "program", "B", "u"])
    write(comparisons, OUT / "05_permutation_resolution_comparison.tsv")
    for size, filename in [(50, "03_PC2_PC8_Top50.tsv"), (100, "04_PC2_PC8_Top100.tsv")]:
        sub = comparisons[comparisons.signature_size.eq(size)]
        ids = ["cohort", "specification", "program", "signature_size", "B", "n_enrolled", "n_evaluable", "family_size"]
        metrics = ["raw_P", "Holm_P", "mc_joint_95_Holm_low", "mc_joint_95_Holm_high", "mc_relation_to_alpha",
                   "first_step_Holm_floor", "at_Holm_floor", "u_th_patient_p", "u_th_exceedances", "status"]
        wide = sub[sub.u.eq(2)][ids].reset_index(drop=True)
        for u in THRESHOLDS:
            wide = pd.concat([wide, sub[sub.u.eq(u)][metrics].reset_index(drop=True).add_prefix(f"PC{u}_")], axis=1)
        write(wide, OUT / filename)
    write(baseline_rows, OUT / "01_baseline_reproduction.tsv")
    return comparisons


def rate(k, n):
    if not n:
        return (np.nan, np.nan, np.nan)
    l, h = proportion_confint(k, n, method="wilson")
    return k/n, l, h


def summarize_simulation(maximum):
    data = read(OUT / f"source_data/simulation_patient_tails_B{maximum}.tsv.gz")
    truth = read(OUT / "source_data/simulation_verified_truth.tsv.gz")
    key = ["mechanism", "world", "program"]
    frames = []
    size_list = [b for b in [199, 999, *BS] if b <= maximum]
    grouped = truth.assign(active=truth.latent_rho.gt(0)).groupby(key).active.sum().rename(
        "truth_active_patients").reset_index()
    for scope, selected in [("STANDARD_SCOPE", data), ("ACTIVE_FIRST_REMOVAL", data[~data.active_case_removed])]:
        for B in size_list:
            p = selected.pivot(index=key, columns="patient_slot", values=f"p_{B}").reindex(columns=range(14))
            assert len(p) == 3360 and p.groupby(level=[0, 1]).size().eq(7).all()
            for u in THRESHOLDS:
                nominal = pc(p.to_numpy(), u)
                adj = holm(nominal.reshape(-1, 7)).ravel()
                state = [decision(value, u, B) for value in adj]
                frames.append(p.index.to_frame(index=False).assign(scope=scope, B=B, u=u,
                    n_evaluable=np.isfinite(p.to_numpy()).sum(axis=1), raw_P=nominal, Holm_P=adj,
                    status=state, supported=np.array(state) == "SUPPORTED"))
    calls = pd.concat(frames, ignore_index=True).merge(grouped, on=key, validate="many_to_one")
    archived = read(baseline("controlled_Q_claims_by_world.tsv.gz")).query("method == 'RAW_RANK'")
    checked = calls[calls.B.isin([199, 999])].merge(archived, left_on=key+["scope"],
                right_on=key+["missingness"], validate="many_to_one")
    for (B, u), group in checked.groupby(["B", "u"]):
        tag = f"{NAMES[u].upper()}_bonferroni_{B}"
        np.testing.assert_allclose(group.Holm_P, group[f"{tag}_holm"], rtol=0, atol=2e-14)
        np.testing.assert_allclose(group.raw_P, group[f"{tag}_p"], rtol=0, atol=2e-14)
        np.testing.assert_array_equal(group.truth_active_patients, group.truth_finite_n_positive)
        np.testing.assert_array_equal(group.n_evaluable_x, group[f"n_{B}"])
    report = []
    compare = calls[calls.B.isin([999, 1000])][key + ["scope", "u", "B", "supported"]].pivot(
        index=key + ["scope", "u"], columns="B", values="supported").rename(
        columns={999:"supported_999", 1000:"supported_1000"}).reset_index()
    calls = calls.merge(compare, on=key+["scope", "u"], validate="many_to_one")
    calls["truth_target"] = calls.truth_active_patients.ge(calls.u)
    write(calls, OUT / "source_data/simulation_world_decisions.tsv.gz")
    for (mech, scope, B, u, prog, truth_flag), g in calls.groupby(
            ["mechanism", "scope", "B", "u", "program", "truth_target"]):
        supported_at_1000 = g.supported_1000
        n = len(g)
        k = int(g.supported.sum())
        point, lo, hi = rate(k, n)
        report.append(dict(mechanism=mech, scope=scope, method="RAW_RANK", B=B, u=u, program=prog,
            truth_target=truth_flag, rule="PC_HOLM", worlds=n, evaluable=int(g.status.ne("NOT_EVALUABLE").sum()),
            positives=k, proportion=point, Wilson_95_low=lo, Wilson_95_high=hi,
            gained_vs_B1000=int((g.supported & ~supported_at_1000).sum()),
            lost_vs_B1000=int((~g.supported & supported_at_1000).sum()),
            proportion_change_vs_B1000=(k-int(supported_at_1000.sum()))/n))
    for (mech, scope, B, u), block in calls.groupby(["mechanism", "scope", "B", "u"]):
        data = block[~block.truth_target].groupby("world")[["supported", "supported_1000"]].any()
        k, n = int(data.supported.sum()), len(data)
        point, lo, hi = rate(k, n)
        available = block[~block.truth_target].assign(ok=lambda d: d.status.ne("NOT_EVALUABLE")).groupby("world").ok.any()
        report.append(dict(mechanism=mech, scope=scope, method="RAW_RANK", B=B, u=u,
            program="ANY_FALSE_IN_FAMILY", truth_target=False, rule="PC_HOLM", worlds=n,
            evaluable=int(available.sum()), positives=k, proportion=point, Wilson_95_low=lo, Wilson_95_high=hi,
            gained_vs_B1000=int((data.supported & ~data.supported_1000).sum()),
            lost_vs_B1000=int((~data.supported & data.supported_1000).sum()),
            proportion_change_vs_B1000=(k-int(data.supported_1000.sum()))/n))
    for (mech, scope, prog, truth_flag), g in archived.assign(
            truth_target=archived.truth_finite_n_positive.ge(8)).groupby(
                ["mechanism", "missingness", "program", "truth_target"]):
        k, n = int(g.FROZEN_Q_supported.sum()), len(g)
        point, lo, hi = rate(k, n)
        report.append(dict(mechanism=mech, scope=scope, method="RAW_RANK", B=199, u=8,
            program=prog, truth_target=truth_flag, rule="MEAN_AND_SIGN_FIXED_REFERENCE", worlds=n,
            evaluable=int(g.FROZEN_Q_evaluable.sum()), positives=k, proportion=point,
            Wilson_95_low=lo, Wilson_95_high=hi))
    summary = pd.DataFrame(report)
    reported = read(baseline("S10_world_level_rates_recomputed.tsv"))
    for row in reported.itertuples(index=False):
        if row.rule not in ["Historical mean-and-sign", "Direct PC8"]:
            continue
        b, rule = (999, "PC_HOLM") if row.rule == "Direct PC8" else (199, "MEAN_AND_SIGN_FIXED_REFERENCE")
        match = summary[(summary.mechanism == row.mechanism) & (summary.program == row.program) &
                        (summary.truth_target == row.majority_truth) & (summary.scope == "STANDARD_SCOPE") &
                        (summary.u == 8) & (summary.rule == rule) & (summary.B == b)].iloc[0]
        assert match.positives == row.positive and match.worlds == row.worlds
    write(summary, OUT / "06_simulation_power_comparison.tsv")
    return summary


def evidence(comparisons):
    e = read(baseline("S5_recomputed_audit_bridge.tsv")).rename(columns={"RMP":"RMP_id", "size":"signature_size"})
    raw = read(baseline("S5_profiles.tsv"), usecols=["RMP", "signature_size", "RAW_max_contribution",
               "EQUAL_max_contribution", "GSE199654_coherence_LOPO_effect_min", "GSE199654_coherence_LOPO_effect_max",
               "GSE199654_coherence_LOPO_sign_consistency"]).rename(columns={"RMP":"RMP_id"})
    e = e.merge(raw, on=["RMP_id", "signature_size"], validate="one_to_one")
    qc = read(baseline("S4_QC_cohort_conditions.tsv")).query("cohort == @COHORT")
    lopo = read(baseline("S10_real_legacy_leave_one_summary.tsv")).set_index("signature_key")
    records = []
    for row in e.itertuples(index=False):
        if not all(pd.notna([row.D, row.R_warning, row.Q_historical_sign_supported, row.P_qualified])):
            label = "INDETERMINATE"
        elif (not row.D) or row.R_warning or (not row.Q_historical_sign_supported):
            label = "Concentration-cautioned or limited support"
        elif row.P_qualified:
            label = "Joint RNA and proteomic contrast support"
        else:
            label = "RNA-domain support without qualified proteomic contrast support"
        assert label == row.EDSC_group
        sig = f"{row.RMP_id}_TOP{row.signature_size}"
        lookup = comparisons[comparisons.signature_key.eq(sig)].set_index(["B", "u"])
        end = comparisons.B.max()
        scope = qc[qc.signature_key.eq(sig)]
        extra = dict(frozen_group_recomputed=label, EDSC_label_changed=False,
                    baseline_LOPO_deletions=int(lopo.loc[sig, "deletions"]),
                    baseline_LOPO_scoped_majority_pass=int(lopo.loc[sig, "scoped_majority_pass"]))
        for r in scope.itertuples(index=False):
            extra[f"archived_QC_{r.condition}_Q_status"] = r.coherence_status
            extra[f"archived_QC_{r.condition}_Q_positive_fraction"] = r.positive_patient_fraction
        for u in THRESHOLDS:
            extra.update({f"PC{u}_old_Holm":lookup.loc[(1000, u), "Holm_P"],
                          f"PC{u}_old_status":lookup.loc[(1000, u), "status"],
                          f"PC{u}_new_Holm":lookup.loc[(end, u), "Holm_P"],
                          f"PC{u}_new_status":lookup.loc[(end, u), "status"],
                          f"PC{u}_decision_changed":lookup.loc[(end, u), "status_changed_from_old"],
                          f"PC{u}_new_B":end})
        records.append(row._asdict() | extra)
    write(records, OUT / "07_old_vs_new_evidence_comparison.tsv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--real-maximum", type=int, default=100000, choices=[10000, 100000])
    parser.add_argument("--simulation-maximum", type=int, default=100000, choices=[10000, 100000])
    args = parser.parse_args()
    comparisons = summarize_real(args.real_maximum)
    simulations = summarize_simulation(args.simulation_maximum)
    evidence(comparisons)
    print(f"Verified {len(comparisons)} real program/threshold/B rows and {len(simulations)} operating-rate rows.")
