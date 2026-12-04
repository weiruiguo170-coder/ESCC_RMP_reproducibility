# Round 2 reproduction

This update uses the public first-round records at commit `147b0852514c7ca1a08b3b891c4617c0b35c4358` and adds the frozen Round 2 analyses. Use Python 3.10.11. Install `requirements.txt` for the archived results and figures. Install `requirements-upstream.txt` for GEO preprocessing and publisher workbook extraction. The analysis dependencies are the versions recorded by the project. Matplotlib uses the original Arial or DejaVu Sans settings. Set `ESCC_INPUT_ROOT` and `ESCC_OUTPUT_ROOT` to separate writable input and output directories when preparing source assays. The input directory defaults to `data/raw`. Generated results default to `results/reproduced`.

## External single-cell RNA coordination (A)

Obtain the author epithelial count matrix and metadata from [GSE199654](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE199654) (the [GEO supplementary directory](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE199nnn/GSE199654/suppl/) provides the deposited files). Place the UMI and metadata files ending in `_epithelial_cells.txt.gz` under `<input>/GSE199654/`. The Phase E reader keeps tumor-origin epithelial cells with 200–5,999 detected genes and mitochondrial fraction below 5%. It produces a nonnegative integer matrix for 14 patients and 2,046 cells. Ten patients pass the 20-cell floor. Subsampling caps an individual patient at 500 cells. Per-patient gene eligibility requires at least 3 detected cells, 5% detection and nonzero variance. Each evaluable signature requires at least 10 genes and at least 20% of on-platform signature genes.

Run the original preprocessing and background generation from the repository root:

```text
python scripts/analysis/external_single_cell/preprocess_gse199654.py
python scripts/analysis/external_single_cell/run_real.py --maximum 100000
python scripts/analysis/external_single_cell/run_simulation.py --maximum 100000
```

Frozen replay: use a separate A output directory (set `ESCC_R2_A_OUTPUT`; it defaults to `<output>/round2/external_rna/`), copy `external_rna/round2/source_data/` to its `source_data/` directory, then run the combined summary and diagnostics from the repository root:

```text
python scripts/analysis/external_single_cell/summarize.py --real-maximum 100000 --simulation-maximum 100000
python scripts/analysis/external_single_cell/plot_diagnostics.py
```

The frozen replay uses the current `summarize.py`, which includes the variable rename applied in this round.

The preprocessing output defaults to `<input>/round2/GSE199654_malignant_ready.h5ad`. Set `ESCC_R2_GSE199654_H5AD` to use an existing copy of that frozen matrix. The real and simulation extensions use seeds 2026120201 and 2026120202. Calibration retains the original ordered matched-set prefix and draws from detection and mean-expression strata. For each evaluable patient, the upper-tail probability is `(exceedances + 1)/(draws + 1)`. Unevaluable patients contribute a conservative value of 1 to the order statistic. For the 14 enrolled patients, `P_PC(u) = min(1, (15-u)*p_(u))`, with the recorded evaluability rule. Holm correction spans C01–C07 separately for u = 2 and u = 8 at each signature size. Simultaneous 95% Monte Carlo limits determine the figure annotations. The reference cohort-mean Q and the nine fixed-cell technical specifications retain their published estimates. PC2 and PC8 describe patient-count support outside the fixed D/R/Q/P criteria.

The two formal seven-program tables and patient-level tails are in [external_rna/round2](../external_rna/round2/). The 1,000- and 10,000-draw rows are labeled prefix sensitivities. The controlled-world summaries preserve both missingness scopes and the reference fourfold-depth comparison.

## Pathological-state cell thresholds (B)

Place the four GSE199654 GEO companion files (UMI, metadata, barcode and feature) together in `<input>/GSE199654/`. Run `python scripts/analysis/pathology_cell_count/run_pathology.py`. The result is written under `<output>/round2/pathology/`. The frozen analysis plan specifies 0, 5, 10 and 20 cells per patient-state, 10,000 patient-blocked permutations (seed 20260827), and BH correction across seven programs for each threshold and signature size. The 20-cell three-state trend is unevaluable. The saved tables under [tissue_rna/round2](../tissue_rna/round2/) support Table S6I and Figure S14.

## Within-tumor protein coherence (C)

- Liu, [PXD021701 and IPX0002501000](https://proteomecentral.proteomexchange.org/cgi/GetDataset?ID=PXD021701), 124 tumors and 124 paired adjacent samples. Place `41467_2021_25202_MOESM3_ESM.xlsx` and `PMC8368010_supplementaryFiles.zip` in `<input>/Liu2021/`. Obtain workbooks from the [source article and its supplements](https://pmc.ncbi.nlm.nih.gov/articles/PMC8368010/). The latter archive supplies `41467_2021_25202_MOESM10_ESM.xlsx`. The input script checks the quantification workbook hash, matches clinical/sample columns and reconstructs the TMT crosswalk from the published figures. If the archive is supplied as a direct download, keep the internal workbook filename unchanged.
- Zhao, [PXD035562](https://proteomecentral.proteomexchange.org/cgi/GetDataset?ID=PXD035562) and PRJNA861875, 60 tumors and a 57-tumor ESTIMATE subset. Place the [source article](https://insight.jci.org/articles/view/171916) supplemental Tables 1 and 2 as `Table1.xlsx` and `Table2.xlsx` in `<input>/Zhao2024/`. Use the publisher Proteomics, clinical and ESTIMATE sheets.

```text
python scripts/analysis/proteomic_coherence/prepare_inputs.py
python scripts/analysis/proteomic_coherence/analysis.py
python scripts/analysis/proteomic_coherence/plot_diagnostics.py
```

The frozen replay uses the current `prepare_inputs.py`, which reads workbook hashes with a chunked `hashlib.sha256` read.

Extraction keeps source accessions and symbols. Analysis collapses eligible accessions within each gene, uses the original Liu log2 values and applies log2 after collapsing Zhao ratios. The primary analysis uses signed pairwise Spearman correlation, a 70% detection/overlap rule, and 10,000 matched sets per evaluable signature. The seed is 20261202. The bootstrap uses 500 patient resamples, a prespecified 64-background-set panel and seed 20261204. BH correction is performed separately for seven programs by cohort, signature size and analysis setting. The archived results include Pearson, 90% detection, alternate seed 20261203, Liu TMT centering and Zhao ESTIMATE comparisons. Match balance and achieved draw counts are retained in `04_matched_null_balance.tsv`. The main output defaults to `<output>/round2/proteomics/` and can be directed with `ESCC_R2_C_OUTPUT`. Source clinical workbooks and sample-linkage tables are regenerated locally from the publisher supplements.

The frozen results in [proteomics/round2](../proteomics/round2/) support the 28 standard estimates in Table S7D, the sensitivity estimates in Table S7E, and Figure S15. `09_contrast_vs_coherence.tsv` reports both measurements on their original scales. For C07, tumor-only excess coherence and the near-zero Liu tumor–adjacent paired abundance effect address different questions. The descriptive evidence domain P uses the paired abundance effect.

## Figures and reporting

```text
python scripts/plot_figures.py Fig9 --output results/figures
python scripts/plot_figures.py FigS15 --output results/figures
```

[Figure inputs](figures.tsv) gives a command, source paths and the original submitted PNG hash for every figure. Round 2 figure rendering consumes the archived statistical tables. Results retain their signed effects, units, confidence intervals and formal test families. GSE188900 uses six analytical patient groups P1–P6 with 6,801 malignant cells. The public source records retain the specimen identifiers and bounded grouping sensitivity.

