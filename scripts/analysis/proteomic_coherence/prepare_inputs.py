"""Cross-check publisher spreadsheets against the inputs used by analysis.py."""
import hashlib
import io
import json
import re
from pathlib import Path
from zipfile import ZipFile
from importlib import import_module

import numpy as np
import openpyxl
import pandas as pd

from os import environ
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from _paths import INPUT_ROOT, OUTPUT_ROOT, data_path

OUT = Path(environ.get("ESCC_R2_C_OUTPUT", OUTPUT_ROOT / "round2/proteomics"))
LIU = INPUT_ROOT / "Liu2021"
ZHAO = INPUT_ROOT / "Zhao2024"


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def open_book(path):
    return openpyxl.load_workbook(path, read_only=True, data_only=True)


def frame(sheet):
    rows = sheet.values
    return pd.DataFrame(rows, columns=next(rows))


def compare(source, extracted, pattern):
    xls = frame(source)
    tab = pd.read_csv(extracted, sep="\t", low_memory=False, keep_default_na=False)
    assert xls.shape == tab.shape and xls.columns.tolist() == tab.columns.tolist()
    for column in xls.columns[:2]:
        assert xls[column].map(lambda value: "" if value is None else str(value)).tolist() == tab[column].tolist()
    samples = [c for c in tab.columns if re.fullmatch(pattern, c)]
    original = xls[samples].apply(pd.to_numeric, errors="coerce").to_numpy()
    copy = tab[samples].replace("", np.nan).apply(pd.to_numeric, errors="raise").to_numpy()
    assert np.array_equal(np.isnan(original), np.isnan(copy))
    finite = np.isfinite(original)
    maximum = float(np.max(np.abs(original[finite] - copy[finite])))
    assert maximum < 1e-12
    return {"rows": len(xls), "sample_columns": samples, "max_abs_copy_difference": maximum}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    liu_path = LIU / "41467_2021_25202_MOESM3_ESM.xlsx"
    sys.path.insert(0, str(ROOT / "scripts/analysis/proteomics"))
    extractor = import_module("extract_author_matrix")
    liu_matrix = LIU / "processed_protein_matrix_author_supdata1.tsv.gz"
    if not liu_matrix.is_file():
        extractor.extract(liu_path, liu_matrix, None)
    liu_book = open_book(liu_path)
    assert sha(liu_path) == "e289aae3279394a326d35ea31db5c5eaa945fdbd68b8e30d187d70a18b39aeac"
    liu = compare(liu_book["b. 9,300 proteins"],
                  LIU / "processed_protein_matrix_author_supdata1.tsv.gz", r"\d+[NT]")
    clinical = frame(liu_book["a. Clinical data"])
    liu["clinical_fields"] = [c for c in clinical if c is not None]
    liu["patients"] = sorted(str(c) for c in clinical["Patient NO."])
    liu["description"] = list(liu_book["Description"].values)[3][0]
    assert len(liu["patients"]) == 124 and len(set(liu["patients"])) == 124
    assert set(liu["sample_columns"]) == {p + t for p in liu["patients"] for t in "NT"}
    with ZipFile(LIU / "PMC8368010_supplementaryFiles.zip") as package:
        member_name = "41467_2021_25202_MOESM10_ESM.xlsx"
        figure_bytes = package.read(member_name)
    fig = open_book(io.BytesIO(figure_bytes))
    batch = frame(fig["Fig. 1e"])
    batch["figure_suffix"] = batch.SampleID.str.extract(r"_(\d+[NT])$", expand=False)
    # Fig. 1e uses a few different numeric suffixes. Fig. S3a contains the
    # same figure sample IDs and quantitative profiles shared with the matrix.
    profiles = list(fig["Fig. S3a"].values)
    # The Fig. S3a SPINK7 values duplicate the KLK13 column. Use the five
    # other plotted profiles. Within-sample contrasts cancel a common offset.
    assert all(row[1] == row[5] for row in profiles[2:] if isinstance(row[0], str) and row[0] in set(batch.SampleID))
    gene_columns = [0, 8, 12, 16, 20]
    fingerprint_genes = [profiles[0][j] for j in gene_columns]
    values = pd.read_csv(LIU / "processed_protein_matrix_author_supdata1.tsv.gz", sep="\t",
                         low_memory=False).set_index("Gene symbol")
    assert all((values.index == g).sum() == 1 for g in fingerprint_genes)
    values = values.loc[fingerprint_genes, liu["sample_columns"]].apply(pd.to_numeric, errors="raise")
    maps = {}
    for row in profiles[2:]:
        if not isinstance(row[0], str) or row[0] not in set(batch.SampleID):
            continue
        assert all(row[j] == row[0] for j in gene_columns)
        shape = np.array([row[j+1] for j in gene_columns], dtype=float)
        assert np.isfinite(shape).all()
        offsets = values.to_numpy() - shape[:, None]
        scores = np.isclose(offsets, offsets[0][None, :], atol=1e-11, rtol=0).sum(axis=0)
        scores[np.array([c[-1] != row[0][-1] for c in values])] = 0
        assert scores.max() == 5
        columns = values.columns[scores == 5].tolist()
        assert len(columns) == 1, (row[0], columns)
        assert row[0] not in maps
        maps[row[0]] = columns[0]
    batch["sample"] = batch.SampleID.map(maps)
    batch["clinical_code"] = batch.SampleID.str.split("_").str[0]
    batch["patient_id"] = batch["sample"].str[:-1]
    assert batch["sample"].is_unique and set(batch["sample"]) == set(liu["sample_columns"])
    assert batch["Class"].eq(batch["sample"].str[-1].map({"T": "Tumor", "N": "Non-tumor"})).all()
    assert batch.groupby("patient_id")["Group"].nunique().eq(1).all()
    assert batch.groupby("patient_id")["clinical_code"].nunique().eq(1).all()
    assert batch.groupby("clinical_code")["patient_id"].nunique().eq(1).all()
    assert set(batch["Group"]) == set(range(1, 26))
    assert batch.groupby("Group").size().sort_values().tolist() == [8]+[10]*24
    batch[["sample", "figure_suffix", "Group"]].rename(columns={"Group": "tmt_plex"}).to_csv(
        OUT / "liu_published_tmt_plex.tsv", sep="\t", index=False)
    liu["plex_source"] = {"workbook": member_name, "sheet": "Fig. 1e",
                          "workbook_sha256": hashlib.sha256(figure_bytes).hexdigest(),
                          "n_plexes": 25, "quantitative_crosswalk_sheet": "Fig. S3a",
                          "fingerprint_genes": fingerprint_genes,
                          "nonidentical_numeric_suffixes": int(batch["sample"].ne(batch.figure_suffix).sum())}
    zhao_book = open_book(ZHAO / "Table2.xlsx")
    zhao_matrix = ZHAO / "protein.tsv.gz"
    if not zhao_matrix.is_file():
        abundance = pd.read_excel(ZHAO / "Table2.xlsx", sheet_name="Proteomics")
        abundance = abundance.rename(columns=lambda column: str(column).strip())
        assert abundance.columns.is_unique
        abundance.to_csv(zhao_matrix, sep="\t", index=False, compression="gzip")
    zhao = compare(zhao_book["Proteomics"], zhao_matrix, r"S\d+[TP]")
    zc = open_book(ZHAO / "Table1.xlsx")
    clinical = frame(zc["Clinical informarion"])
    assert clinical["Sample ID"].str.fullmatch(r"\d{2}EC\d{4}").all()
    zhao["clinical_fields"] = clinical.columns.tolist()
    zhao["patients"] = sorted("S" + str(v)[-3:] for v in clinical["Sample ID"])
    assert len(zhao["patients"]) == 60 and len(set(zhao["patients"])) == 60
    assert set(zhao["sample_columns"]) == {p + t for p in zhao["patients"] for t in "TP"}
    estimate = frame(zhao_book["ESTIMATE"])
    estimate = estimate.loc[estimate.ID.str.endswith("T")].sort_values("ID")
    assert len(estimate) == 57 and estimate["ID"].is_unique
    assert set(estimate.ID).issubset(zhao["sample_columns"]) and estimate.TumorPurity.between(0, 1).all()
    estimate.to_csv(OUT / "zhao_published_estimate.tsv", sep="\t", index=False)
    (OUT / "workbook_checks.json").write_text(
        json.dumps({"Liu": liu, "Zhao": zhao, "zhao_estimate_tumor_n": len(estimate)}, indent=2),
        encoding="utf-8")
    print("Publisher workbook agreement and clinical sample joins verified", flush=True)


if __name__ == "__main__":
    main()
