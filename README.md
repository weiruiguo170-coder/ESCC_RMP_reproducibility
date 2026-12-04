# ESCC recurrent malignant transcriptional programs

**Patient-aware multidimensional evidence assessment of recurrent malignant transcriptional programs in esophageal squamous cell carcinoma**  
Ruiguo Wei and Gaofeng Liang  
Manuscript in revision at *Functional & Integrative Genomics*

## Project overview

This study uses esophageal squamous cell carcinoma (ESCC) to evaluate what recurrent malignant-cell transcriptional programs support across patients and assays. Independent consensus non-negative matrix factorization (cNMF) fits in GSE160269 and GSE188900 yielded seven reciprocal program matches (C01–C07). Ordered Top50 signatures and nested Top100 signatures were frozen before downstream evaluation. Patient-contribution analyses quantify source concentration under cell-weighted and equal-patient weighting.

The workflow evaluates program recurrence, patient representation, external RNA coordination, tissue RNA and histology, clinical associations, proteomic measurements, and exploratory organoid response on their respective scales and at their appropriate observation units. The claim-specific profiles preserve uncertainty and evaluability by domain. The descriptive EDSC rules in Supplementary Table S5 summarize specified discovery, representation, reference RNA and paired-protein conditions. The final profiles retain the independent patient-count and within-tumor protein-coherence results alongside those conditions.

## Repository structure

```text
.
├── README.md, LICENSE, CITATION.cff
├── requirements.txt, requirements-upstream.txt
├── metadata/
│   ├── catalog.json                 # Repository-relative paths, dimensions and logical SHA-256 hashes
│   ├── current_parameters.json     # First-round settings and seeds
│   └── config/, discovery/, evidence/, pdo/, quality/, reference_programs/, tissue_rna/
├── signatures/                      # Seven ordered Top50 and seven ordered Top100 gene lists
├── discovery/                       # Independent cNMF and matching inputs and outputs
├── quality/, reference_programs/     # CNV, source-grouping and published-program comparisons
├── external_rna/
│   ├── …                             # First-round expression, coordination and QC results
│   └── round2/                       # A tables, baseline records and source_data/
├── tissue_rna/
│   ├── …                             # Bulk, pathology and clinical results
│   └── round2/                       # B tables, baseline/ and source_data/
├── proteomics/
│   ├── …                             # Paired protein contrasts and member effects
│   └── round2/                       # C tables, null/bootstrap draws and bootstrap_panels/
├── second_proteome/, pdo/, evidence/  # Cross-cohort, organoid and claim-specific results
├── figures/                          # Main and supplementary figure inputs, including round2/
├── docs/                             # Acquisition, Round 2 protocol, methods and TSV indexes
├── scripts/
│   ├── _paths.py, verify.py, replay.py, plot_figures.py
│   ├── analysis/
│   │   ├── preprocessing/, discovery/, quality/, external/, revision/
│   │   ├── tissue/, proteomics/, pdo/, evidence/, simulation/
│   │   └── external_single_cell/, pathology_cell_count/, proteomic_coherence/
│   ├── evidence/, validation/
│   └── plotting/                     # Retained renderers and round2/ dispatch
└── Selected root TSVs                # Indexed discovery, matching, patient, simulation and evidence inputs
```

The catalog and [dataset index](docs/datasets.tsv) give exact paths for the root tables and domain-specific records. The [supplementary table index](docs/supplementary_tables.tsv) maps Tables S1–S10 to their machine-readable files. Online Resource 1 accompanies the manuscript and contains Methods M1–M8, Tables S1–S10 and Figures S1–S15. `data/raw/` and `results/` are local working directories created for acquisition and execution. The frozen data remain at the paths recorded in `metadata/catalog.json` and the Round 2 result directories above.

## Data availability

| Source | Role and acquisition |
| --- | --- |
| [GSE160269](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE160269) and [GSE188900](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE188900) | Obtain author UMI matrices and specimen and epithelial annotations from GEO. These are the independent discovery cohorts (60 patients and 44,547 cells, and six analytical patient groups P1–P6 and 6,801 cells, respectively). |
| [GSE196756](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE196756) | Obtain author UMI and tissue annotations from GEO and the GRCh38 release-112 gene annotation for the auxiliary epithelial and CNV audit. |
| [GSE199654](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE199654), [GSE203067](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE203067), and [GSE273127](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE273127) | Obtain epithelial counts and annotations from GEO for external expression and coordination. GSE199654 also supplies the pathology analysis. GSE203067 contributes descriptive evidence (two of four patients evaluable). GSE273127 was screened and excluded. |
| [GSE53625](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE53625) | Obtain GSE53622/GSE53624 series matrices, GPL18109 probe mapping and official endpoint tables. These cohorts supply 60 and 119 tumor–adjacent pairs and the clinical analysis. |
| [Liu et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC8368010/), [PXD021701](https://proteomecentral.proteomexchange.org/cgi/GetDataset?ID=PXD021701), IPX0002501000 | Obtain the source log2 abundance and sample annotations from the publisher supplements. The study uses 124 tumor–adjacent pairs and 124 tumors for the respective paired and coherence analyses. |
| [Zhao et al.](https://insight.jci.org/articles/view/171916), [PXD035562](https://proteomecentral.proteomexchange.org/cgi/GetDataset?ID=PXD035562), [PRJNA861875](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA861875) | Obtain the source RNA, proteomics, clinical and ESTIMATE sheets from the publisher supplements. The tissue comparison uses the 57-case paired subset. The tumor-only coherence analysis uses 60 tumors, with ESTIMATE sensitivity in the available 57. |
| [GSE269447](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE269447) and the [PDO source study](https://doi.org/10.1038/s42003-025-07869-4) | Obtain GEO TPM and the publisher cisplatin assay workbook. The author-AUC analysis uses ten models. The Day-15 fixed-dose analysis uses 12 models, nine overlapping the AUC series. |

The repository includes frozen signatures, derived cohort and patient-level records, complete statistical families, matched-background and bootstrap records used for replay, and main and supplementary figure inputs. Full count matrices, clinical and proteomic source workbooks, complete third-party gene-set libraries and source sample-linkage workbooks are outside the distributed payload. Acquire upstream material under the source terms and any applicable access conditions. The [data acquisition guide](docs/data_access.md) documents source paths, annotation resources and the Zhang and Gavish reference-program comparisons. [Round 2 acquisition instructions](docs/round2.md) give the GEO and publisher file names needed by the added modules.

## Software environment

The recorded and tested replay environment uses Python **3.10.11**, NumPy 2.2.6, SciPy 1.15.3, pandas 2.3.3, statsmodels 0.14.6, Matplotlib 3.10.9 and Pillow 12.3.0. The raw-data environment also pins cNMF 1.7.1, infercnvpy 0.6.1, Scanpy 1.11.5, AnnData 0.11.4, scikit-learn 1.7.2 and openpyxl 3.1.5. Numba 0.67.0 and llvmlite 0.49.0 support the extended sampling. The pinned requirement files list the remaining dependencies. The optional author-RDS extraction scripts use R. The original R version was unrecorded.

Create an environment from the repository root with Python 3.10.11, activate it, and install the replay requirements.

```text
python -m venv .venv
```

Use `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in a POSIX shell.

```text
python -m pip install -r requirements.txt
```

Install `requirements-upstream.txt` for raw-data work. Run commands from the repository root. Set `ESCC_INPUT_ROOT` to a separate working input tree and `ESCC_OUTPUT_ROOT` to a writable results tree. The defaults are `data/raw/` and `results/reproduced/`. Several original modules use `data/raw/`, `data/interim/` or `results/` **inside** `ESCC_INPUT_ROOT`. The Round 2 GEO and proteomics modules read directly from cohort subfolders inside `ESCC_INPUT_ROOT`. Follow the script-specific paths in the acquisition guide and table below. First-round seeds and configurations are in [current_parameters.json](metadata/current_parameters.json) and `metadata/config/`. Round 2 seeds are recorded with each module below.

## Quick reproduction from frozen results

```text
python scripts/verify.py
python scripts/plot_figures.py Fig9 --output results/figures
python scripts/plot_figures.py FigS15 --output results/figures
```

The verification command checks catalog integrity and ordered signatures, reconstructs the parameter grid, and replays discovery, first-round patient-level RNA, paired proteins, exact PDO tests, clinical endpoints, evidence rules and figure inputs. `--output results/reproduced/verification` retains regenerated verification tables. Figure commands draw from included derived records. Raw fitting, source-assay preprocessing, full resampling and count simulation are separate workflows.

## Complete analysis workflow

The commands below identify the analysis entry points in scientific order. Source regeneration requires the deposited assays and their matching annotations, the configured cohort layout and prior-stage intermediates. File arguments written as `<...>` are placeholders to replace with paths or values. For the original cNMF and sensitivity workflows, stage the historical intermediates required by the scripts before starting downstream commands. Independent factorization, matched backgrounds, patient bootstrap and count-level simulation can require substantial compute and storage. The repository provides a verified frozen-results route and source-stage entry points. A single unattended raw-to-final pipeline has not been verified.

| Stage | Entry point and prerequisites |
| --- | --- |
| 1. Single-cell preparation | `python scripts/analysis/preprocessing/build_gse160269.py --matrix <UMI> --metadata <annotation> --output <preflight.h5ad> --audit <audit-path>`. For the 10x inputs, `python scripts/analysis/preprocessing/build_10x.py --dataset GSE188900 --input-root <10x-directory> --output <preflight.h5ad> --audit <audit-path>`. Run `python scripts/analysis/preprocessing/prepare_cohorts.py --dataset <GSE160269-or-GSE188900> --preflight <preflight.h5ad> --output <prepared.h5ad> --log <log-file>` with the applicable author metadata options. The same 10x builder accepts GSE196756 for the auxiliary CNV branch. Its CNV audit uses `scripts/analysis/preprocessing/cnv_original.py` and `scripts/analysis/quality/cnv_repair.py` with the deposited annotation and GRCh38 GTF. |
| 2. Independent cNMF and matching | `python scripts/analysis/discovery/cnmf_pilot.py --cohort <accession> --input <prepared-counts.h5ad> --cohort-dir <pilot-output> --ks <candidate-ranks>` and `python scripts/analysis/discovery/cnmf_formal.py --cohort <accession> --input <prepared-counts.h5ad>`. Use the frozen rank records in `candidate_rank_diagnostics.tsv` and the cohort configurations in `discovery/`. The formal driver checks the input against `results/cnmf_pilot/input_manifest.tsv` under the input tree. Prepare that local TSV with `cohort` and `sha256` columns using the input hashes in the corresponding `discovery/<accession>/exact_configuration.json`. The check is for the archived count-file bytes, so byte-different regenerated inputs require independent provenance review. Run `python scripts/analysis/discovery/matching.py` after staging formal spectra, scores and their accompanying QC. |
| 3. Patient contribution and dominance | `python scripts/analysis/discovery/patient_contributions.py` on staged pilot manifests, cell metadata and formal usage. The frozen `unit_level_contributions.tsv` and `weighting_summary.tsv` include cell-weighted and equal-patient results. The bounded GSE188900 grouping assessment is in `quality/bounded_donor_sensitivity.tsv`. |
| 4. Frozen signatures | `python scripts/analysis/discovery/signatures.py` uses the matched discovery outputs and frozen construction configuration. Downstream analyses use the supplied ordered lists in `signatures/`. `python scripts/validation/inputs.py` checks all 14 lists and the Top50 nesting within Top100. |
| 5. External single-cell RNA | `python scripts/analysis/external/preprocess.py` followed by `python scripts/analysis/external/expression.py` for author-annotated cohorts. `python scripts/analysis/revision/external.py` uses staged external count/score intermediates for the reference coordination analysis. The final high-resolution GSE199654 workflow is described under A below. |
| 6. Patient-level partial conjunction | `python scripts/replay.py` recounts the first-round patient-level tests. Use `external_rna/round2/03_PC2_PC8_Top50.tsv` and `external_rna/round2/04_PC2_PC8_Top100.tsv` for the final high-resolution families and see A below for their generating inputs. |
| 7. Bulk transcriptomics | `python scripts/analysis/tissue/array_annotation.py` prepares the GPL18109/HGNC mapping. `python scripts/analysis/tissue/bulk.py` evaluates within-tumor contexts and paired shifts from the GSE53625 subseries. |
| 8. Pathological states | `python scripts/analysis/tissue/pathology.py` runs the original cross-sectional state analysis from the GSE199654 inputs. `python scripts/analysis/pathology_cell_count/run_pathology.py` evaluates the Round 2 minimum-cell thresholds. |
| 9. Clinical associations | `python scripts/analysis/revision/clinical.py` uses official clinical workbooks and staged tumor RNA scores for the exploratory clinicopathologic and survival analyses. `python scripts/validation/clinical.py` checks the frozen families and endpoint availability. |
| 10. Paired tumor–adjacent protein contrasts | `python scripts/analysis/proteomics/paired_protein.py` uses the author abundance and pair-map inputs. `python scripts/analysis/proteomics/extract_author_matrix.py <workbook.xlsx> <output.tsv>` extracts the Liu author workbook. `python scripts/analysis/proteomics/second_cohort.py` uses the author-derived Zhao RNA and protein tables in `second_proteome/` under the input tree. |
| 11. Within-tumor protein coherence | `python scripts/analysis/proteomic_coherence/prepare_inputs.py` and `python scripts/analysis/proteomic_coherence/analysis.py` run the cohort-specific extraction and coherence analysis from publisher workbooks. See C below. |
| 12. Exploratory PDO cisplatin response | `python scripts/analysis/pdo/scoring.py` scores source TPM and uses the assay records. `python scripts/replay.py` and `python scripts/validation/day15.py` replay the original exact AUC and Day-15 inference, respectively, from frozen records. |
| 13. Claim-specific evidence profiles | `python scripts/validation/framework.py` verifies claim and domain-mask summaries. `python scripts/evidence/grid.py` verifies exact reconstruction of the 967,680-row sensitivity grid from the frozen inputs. The full grid is generated separately on request by the script. |
| 14. Sensitivity and simulation | `python scripts/analysis/simulation/controlled_worlds.py` generates controlled worlds from staged cohort count inputs. `python scripts/analysis/simulation/patient_tails.py` reconstructs the simulated patient tails. `python scripts/analysis/simulation/patient_claims.py` runs the separate real-patient specification and leave-one-patient checks. The included truth, patient-tail, technical-condition and decision tables retain the settings used for the reported summaries. See A for the higher-resolution extension. |

## Second-round revision analyses

### A. High-resolution patient-level partial conjunction

GSE199654 contributed 14 enrolled patients, ten of whom were evaluable under the reference criteria. Extend the ordered matched-background series to 100,000 draws per evaluable patient and signature. PC2 and PC8 assess whether positive coordination is supported in at least two or at least eight of the enrolled patients, respectively. The patient upper tail is `(exceedances + 1)/(draws + 1)`. Unevaluable patients enter the order statistic with a value of 1. The partial conjunction uses `min(1, (15 - u) * p_(u))`, subject to the evaluability rule. Holm correction applies across seven programs separately for each `u` and signature size. The tables retain the 1,000- and 10,000-draw prefix sensitivities and simultaneous Monte Carlo limits. Cohort-mean Q and the original technical specifications retain their reported estimates.

Place the deposited epithelial UMI and metadata files in `GSE199654/` under `ESCC_INPUT_ROOT`. The high-resolution generator uses the frozen reference background order in `external_rna/round2/baseline/` and writes to `round2/external_rna/` under `ESCC_OUTPUT_ROOT` unless `ESCC_R2_A_OUTPUT` is set. `ESCC_R2_GSE199654_H5AD` can point to the matching prepared matrix. The real and simulation extension seeds are 2026120201 and 2026120202.

```text
python scripts/analysis/external_single_cell/preprocess_gse199654.py
python scripts/analysis/external_single_cell/run_real.py --maximum 100000
python scripts/analysis/external_single_cell/run_simulation.py --maximum 100000
```

For the final results and figures, use the archived tables in [external_rna/round2](external_rna/round2/). The [Round 2 protocol](docs/round2.md) gives the verified command to replay the real-patient stage from archived draws. The combined `summarize.py` CLI runs the frozen replay from archived draws; see `docs/round2.md` for the archived replay. The archived simulated-world tables remain available for figure reproduction.

### B. Pathology minimum-cell-count sensitivity

The GSE199654 patient-state analysis uses minimum counts of 0, 5, 10 and 20 QC-passing cells, with 10 as the prespecified primary threshold. The analysis uses 10,000 patient-blocked permutations with seed 20260827 and BH correction for the seven programs within each threshold, size and analysis family. The three-state trend at 20 cells is marked unevaluable. The outputs in [tissue_rna/round2](tissue_rna/round2/) support Table S6I and Figure S14.

Place the four epithelial UMI, metadata, barcode and feature files in `GSE199654/` under `ESCC_INPUT_ROOT`, preserving the GEO filenames.

```text
python scripts/analysis/pathology_cell_count/run_pathology.py
```

Results are written to `round2/pathology/` under `ESCC_OUTPUT_ROOT` by default. The driver accepts `--root` and `--out`.

### C. Within-tumor protein coherence

The standard analysis measures signed Spearman coordination among detected signature proteins across 124 Liu tumors and 60 independent Zhao tumors. The primary specification uses 70% detection and overlap rules, 10,000 protein sets matched to the evaluable signature, and seed 20261202. The patient bootstrap uses 500 resamples, a prespecified 64-background-set panel and seed 20261204. Cohort, signature-size and analysis-setting families have separate BH correction across the seven programs. Pearson, stricter detection, alternate-seed, TMT-plex and ESTIMATE analyses are retained in the sensitivity results.

Within-tumor coherence measures cross-patient covariation among proteins within the tumor cohort. The paired tumor–adjacent analysis measures the direction and magnitude of the within-pair abundance change. Both measurements are available on their original scales. The descriptive P criterion uses the paired abundance contrast.

Place `41467_2021_25202_MOESM3_ESM.xlsx` and `PMC8368010_supplementaryFiles.zip` in `Liu2021/` and the Zhao `Table1.xlsx` and `Table2.xlsx` in `Zhao2024/` under `ESCC_INPUT_ROOT`. The archive supplies `41467_2021_25202_MOESM10_ESM.xlsx`. Use the original workbooks and sheet structure. In the documented Python 3.10.11 environment, `prepare_inputs.py` reads workbook hashes with a chunked `hashlib.sha256` read, so no manual correction is needed. The archived results, figure commands and frozen verification run in the documented environment.

```text
python scripts/analysis/proteomic_coherence/prepare_inputs.py
python scripts/analysis/proteomic_coherence/analysis.py
python scripts/analysis/proteomic_coherence/plot_diagnostics.py
```

The default output is `round2/proteomics/` under `ESCC_OUTPUT_ROOT`. Override it with `ESCC_R2_C_OUTPUT`. To draw diagnostic plots from the frozen results, copy [proteomics/round2](proteomics/round2/) to a writable output directory and point `ESCC_R2_C_OUTPUT` there before running `plot_diagnostics.py`. Table S7D uses the `standard` rows from `08_sensitivity_analysis.tsv` for both cohorts and both signature sizes. Table S7E uses the corresponding sensitivity settings. `09_contrast_vs_coherence.tsv` links the Liu coherence and paired-contrast results.

## Final figures

All nine main figures and fifteen supplementary figures can be redrawn from the bundled inputs. Regenerating those inputs from source assays follows the analysis workflow above. The [figure index](docs/figures.tsv) records the main source files and submitted PNG checksums. In the tested environment, the nine Round 2 renderer outputs matched the submitted PNG checksums, including Fig. 9, Fig. S14 and Fig. S15. The 15 retained renderers produced new PNG files from the indexed inputs. Archival PNG checksums and the ability to redraw from source tables document different aspects of figure reproducibility. The following commands assume the repository root and use the same output option throughout.

| Figure | Renderer in `scripts/plotting/` | Principal frozen inputs | Run from repository root | Output directory |
| --- | --- | --- | --- | --- |
| Fig1 | `round2/patches.py` | `figures/workflow.tsv`, `figures/round2/Fig1/cohort_cell_counts.tsv`, `formal_cnmf.tsv`, `external_rna/round2/03_PC2_PC8_Top50.tsv`, `proteomics/round2/08_sensitivity_analysis.tsv`, `proteomics/round2/01_proteomic_data_admission_audit.tsv` | `python scripts/plot_figures.py Fig1 --output results/figures` | `results/figures/Main_Figures/` |
| Fig2 | `final_display.py` | `all_80_pairs.tsv`, `matching_margins.tsv`, `program_annotation.tsv` | `python scripts/plot_figures.py Fig2 --output results/figures` | `results/figures/` |
| Fig3 | `cohorts.py + workflow.py` | `quality/cnmf_input_cell_counts.tsv`, `formal_cnmf.tsv`, `weighting_summary.tsv` | `python scripts/plot_figures.py Fig3 --output results/figures` | `results/figures/` |
| Fig4 | `tissue.py` | `external_rna/original_expression_summary.tsv`, `external_rna/patient_expression.tsv`, `external_rna/Q_summary.tsv`, `external_rna/patient_Q.tsv` | `python scripts/plot_figures.py Fig4 --output results/figures` | `results/figures/` |
| Fig5 | `tissue.py` | `tissue_rna/bulk_context.tsv`, `tissue_rna/bulk_paired_effects.tsv`, `tissue_rna/bulk_patient_scores.tsv`, `tissue_rna/bulk_subseries_counts.tsv` | `python scripts/plot_figures.py Fig5 --output results/figures` | `results/figures/` |
| Fig6 | `round2/patches.py` | `figures/round2/Fig6/S6_ordered_state_models.tsv`, `figures/round2/Fig6/S6_patient_state_scores.tsv`, `figures/round2/Fig6/S6_paired_state_contrasts.tsv` | `python scripts/plot_figures.py Fig6 --output results/figures` | `results/figures/Main_Figures/` |
| Fig7 | `tissue.py` | `proteomics/proteomic_contrasts.tsv`, `proteomics/paired_proteomic_scores.tsv`, `proteomics/Liu_gene_effects.tsv` | `python scripts/plot_figures.py Fig7 --output results/figures` | `results/figures/` |
| Fig8 | `evidence.py` | `pdo/scores_endpoints.tsv`, `pdo/PDO_exact_results.tsv` | `python scripts/plot_figures.py Fig8 --output results/figures` | `results/figures/` |
| Fig9 | `round2/patches.py` | `figures/Fig9_input_data.tsv`, `external_rna/round2/03_PC2_PC8_Top50.tsv` | `python scripts/plot_figures.py Fig9 --output results/figures` | `results/figures/Main_Figures/` |
| FigS1 | `discovery.py` | `candidate_rank_diagnostics.tsv` | `python scripts/plot_figures.py FigS1 --output results/figures` | `results/figures/` |
| FigS2 | `evidence.py` | `proteomics/proteomic_contrasts.tsv` | `python scripts/plot_figures.py FigS2 --output results/figures` | `results/figures/` |
| FigS3 | `evidence.py` | `proteomics/Liu_gene_effects.tsv`, `proteomics/Liu_mixed_directions.tsv` | `python scripts/plot_figures.py FigS3 --output results/figures` | `results/figures/` |
| FigS4 | `final_display.py` | `pdo/scores_endpoints.tsv`, `pdo/PDO_exact_results.tsv` | `python scripts/plot_figures.py FigS4 --output results/figures` | `results/figures/` |
| FigS5 | `evidence.py` | `pdo/scores_endpoints.tsv`, `pdo/PDO_exact_results.tsv` | `python scripts/plot_figures.py FigS5 --output results/figures` | `results/figures/` |
| FigS6 | `protein_pdo.py` | `proteomics/cross_cohort_gene_effects.tsv`, `proteomics/cross_cohort_gene_concordance.tsv` | `python scripts/plot_figures.py FigS6 --output results/figures` | `results/figures/` |
| FigS7 | `protein_pdo.py` | `pdo/day15_membership_scores.tsv`, `pdo/PDO_day15_exact.tsv` | `python scripts/plot_figures.py FigS7 --output results/figures` | `results/figures/` |
| FigS8 | `round2/patches.py` | `figures/condition_summary.tsv`, `figures/round2/FigS8/domain_masking_summary.tsv`, `figures/round2/FigS8/program_profiles.tsv`, `figures/strategy_counts.tsv`, `figures/round2/FigS8/technical_conditions.tsv` | `python scripts/plot_figures.py FigS8 --output results/figures` | `results/figures/Supplementary_Figures/` |
| FigS9 | `round2/patches.py` | `external_rna/round2/06_simulation_power_comparison.tsv`, `figures/round2/FigS9/S10_world_level_rates_recomputed.tsv`, `figures/round2/FigS9/S10_controlled_sensitivity_depth_predictiveness.tsv` | `python scripts/plot_figures.py FigS9 --output results/figures` | `results/figures/Supplementary_Figures/` |
| FigS10 | `round2/patches.py` | `figures/round2/evidence/evidence_rule_impact.tsv` | `python scripts/plot_figures.py FigS10 --output results/figures` | `results/figures/Supplementary_Figures/` |
| FigS11 | `round2/patches.py` | `figures/round2/FigS11/PATIENT_SUBSET_COUNTS.tsv`, `figures/round2/FigS11/S1_CNV_configurations_by_patient.tsv` | `python scripts/plot_figures.py FigS11 --output results/figures` | `results/figures/Supplementary_Figures/` |
| FigS12 | `final_display.py` | `quality/bounded_donor_sensitivity.tsv` | `python scripts/plot_figures.py FigS12 --output results/figures` | `results/figures/` |
| FigS13 | `supplements.py` | `pdo/PDO_robustness_LOO.tsv`, `pdo/PDO_robustness_L2O.tsv` | `python scripts/plot_figures.py FigS13 --output results/figures` | `results/figures/` |
| FigS14 | `round2/new_supplement.py` | `tissue_rna/round2/03_threshold_sample_retention.tsv`, `tissue_rna/round2/05_pathology_sensitivity_Top50.tsv`, `tissue_rna/round2/06_pathology_sensitivity_Top100.tsv` | `python scripts/plot_figures.py FigS14 --output results/figures` | `results/figures/Supplementary_Figures/` |
| FigS15 | `round2/new_supplement.py` | `proteomics/round2/08_sensitivity_analysis.tsv`, `proteomics/round2/09_contrast_vs_coherence.tsv` | `python scripts/plot_figures.py FigS15 --output results/figures` | `results/figures/Supplementary_Figures/` |

Each command writes PDF, SVG and PNG. The nine Round 2 renders also write TIFF. The renderer names appear relative to `scripts/plotting/`.

## Citation, archive and contact

Wei, R. and Liang, G. *Patient-aware multidimensional evidence assessment of recurrent malignant transcriptional programs in esophageal squamous cell carcinoma*. Manuscript in revision at *Functional & Integrative Genomics*. Cite the code commit used alongside the manuscript.

The first-round public version is identified by commit [147b0852514c7ca1a08b3b891c4617c0b35c4358](https://github.com/weiruiguo170-coder/ESCC_RMP_reproducibility/tree/147b0852514c7ca1a08b3b891c4617c0b35c4358).

The fixed second-round reproducibility archive is available through Zenodo ([DOI: 10.5281/zenodo.24784142](https://doi.org/10.5281/zenodo.24784142)) and corresponds to GitHub commit [5df683b691b865b0af611d51b19b21164149c78b](https://github.com/weiruiguo170-coder/ESCC_RMP_reproducibility/tree/5df683b691b865b0af611d51b19b21164149c78b), which contains the corrected directory structure, frozen analysis results, reproducibility scripts, and figure source data.

The historical GitHub tag `v2.0.0` points to the earlier flattened snapshot and should not be used as the reference for the corrected second-round archive. Subsequent documentation-only corrections do not alter the archived scientific results or analysis code. The README bundled inside the Zenodo archive still carries the earlier version mapping; the mapping stated here supersedes it.

Correspondence may be addressed to Gaofeng Liang (lgfeng990448@163.com).

## License

The repository code is available under the historical MIT license. Public-database data and third-party resources remain subject to their original terms. See [LICENSE](LICENSE).

