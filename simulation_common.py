"""Count, rank and matching helpers used by the high-resolution simulation."""
import anndata
import numpy as np
from scipy import sparse
from scipy.stats import rankdata

RMPS = [f"RMP_C{i:02d}" for i in range(1, 8)]


def signatures(audit):
    output = {}
    for rmp in RMPS:
        for n in [50, 100]:
            path = audit.source(f"06_rmp_annotation/{rmp}_signature_top{n}.txt")
            members = path.read_text(encoding="utf-8-sig").splitlines()
            assert len(members) == len(set(members)) == n
            output[f"{rmp}_TOP{n}"] = members
    return output


def load_counts(audit, cohort):
    data = anndata.read_h5ad(audit.source(
        f"05_phase_E_external_validation/03_processed_external_data/{cohort}_malignant_ready.h5ad"))
    x = sparse.csr_matrix(data.X)
    assert x.nnz and (x.data >= 0).all() and np.equal(x.data, np.floor(x.data)).all()
    assert data.var_names.is_unique
    return x, data.var_names.to_numpy(), data.obs.patient_id.astype(str)


def rng(*components):
    return np.random.default_rng(np.random.SeedSequence(components))


def standardize(x):
    centered = x - x.mean(axis=0)
    sd = centered.std(axis=0)
    return centered / np.where(sd > 1e-12, sd, np.nan)


def rank_expression(counts, depth):
    x = np.log1p(counts / depth[:, None] * 1e4)
    return standardize(rankdata(x, axis=0)), x


def composition(z):
    return z.T @ z / len(z)


def edge_values(matrix, subsets):
    a, b = np.triu_indices(subsets.shape[-1], 1)
    return matrix[subsets[..., a], subsets[..., b]]


def mean_edges(matrix, sets):
    edges = edge_values(matrix, sets)
    valid = np.isfinite(edges)
    n = valid.sum(axis=-1)
    return (np.divide(np.nansum(edges, axis=-1), n, out=np.full(n.shape, np.nan), where=n > 0),
            n / edges.shape[-1])
