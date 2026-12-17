"""Check cell identity, vocabulary coverage, token-panel membership, and overlaps."""

import json

import numpy as np
import pandas as pd
from scipy import sparse

from common import DATA, CFG, MODELS, PANELS, C, R, gene_list, load_matrix, log
from tokens import load_inputs


def observed(method, panel):
    genes = gene_list(panel)
    j = var.index.get_indexer(genes)
    assert np.min(j) >= 0
    candidate = counts[:, j].tocsr()
    n = np.diff(candidate.indptr)
    assert n.min() > 0
    recognized = len(j)
    before = n
    if method == "Expression":
        expr, _ = load_matrix(method, panel, ids)
        assert np.array_equal(np.count_nonzero(expr, axis=1), n)
        keep = n
        out = sparse.csr_matrix(
            (np.ones(candidate.nnz, dtype=bool), j[candidate.indices].astype("int32"), candidate.indptr),
            shape=counts.shape,
        )
    else:
        off, codes, values, before = load_inputs(method, panel, ids)

        gpt = method == "scGPT"
        keep = np.diff(off) - int(gpt)
        np.testing.assert_array_equal(
            keep,
            np.minimum(
                before, CFG["lower_gene_cap"] if panel == "limited5000" else (1199 if gpt else 2048)
            ),
        )
        if gpt:
            assert np.all(codes[off[:-1]] == cls)
            codes = np.delete(codes, off[:-1])
        index = var.scgpt_id if gpt else var.geneformer_id
        supported = (index.iloc[j].values >= 0) if gpt else var.in_geneformer.iloc[j].values
        j = j[supported]
        recognized = len(j)
        assert index.iloc[j].is_unique and np.all(index.iloc[j] >= 0)
        np.testing.assert_array_equal(before, np.diff(counts[:, j].indptr))
        assert np.all(before <= n) and np.all(keep > 0)
        if len(genes) <= 1000:
            np.testing.assert_array_equal(keep, before)
        lookup = np.full(index.max() + 1, -1, dtype="int32")
        lookup[index.values[j]] = j
        col = lookup[codes]
        assert col.min() >= 0
        out = sparse.csr_matrix(
            (np.ones(len(col), dtype=bool), col, np.r_[0, np.cumsum(keep)]), shape=counts.shape
        )
        out.sum_duplicates()
        out.sort_indices()
        assert out.nnz == len(col)
        # Every retained gene is present in this exact cell in the original count layer.
        assert out.multiply(counts).nnz == out.nnz
    out.sort_indices()
    cell = pd.DataFrame(
        dict(
            cell_id=ids,
            method=method,
            panel=panel,
            tech=obs.tech,
            candidates=len(genes),
            recognized=recognized,
            coverage=recognized / len(genes),
            expressed=n,
            retained=keep,
            supported_expressed=before,
            clipped=keep < before,
        )
    )
    cells.append(cell)
    for name, group in [("all", cell), *cell.groupby("tech", observed=True)]:
        d = dict(
            method=method,
            panel=panel,
            tech=name,
            cells=len(group),
            candidates=len(genes),
            recognized=recognized,
            coverage=recognized / len(genes),
            clipped_cells=int(group.clipped.sum()),
            clipped_fraction=group.clipped.mean(),
            min_retained=group.retained.min(),
        )
        for key in ("expressed", "supported_expressed", "retained"):
            for q in (10, 25, 50, 75, 90):
                d[key + "_p" + str(q)] = np.percentile(group[key], q)
        rows.append(d)
    return out


def overlap(a, b, ma, mb, panel):
    common = np.asarray(ma.multiply(mb).sum(1)).ravel()
    na = np.diff(ma.indptr)
    nb = np.diff(mb.indptr)
    pairs.append(
        dict(
            panel=panel,
            method_a=a,
            method_b=b,
            same_set_cells=int(((common == na) & (common == nb)).sum()),
            intersection_median=np.median(common),
            mean_fraction_a=np.mean(common / na),
            mean_fraction_b=np.mean(common / nb),
            mean_jaccard=np.mean(common / (na + nb - common)),
        )
    )


if __name__ == "__main__":
    obs = pd.read_csv(R / "cells.csv")
    ids = obs.cell_id.to_numpy(str)
    var = pd.read_csv(R / "vocabulary.csv", index_col=0, keep_default_na=False)
    counts = sparse.load_npz(C / "counts.npz")
    cls = json.loads((DATA / "scgpt/vocab.json").read_text())["<cls>"]
    pairs, rows, cells = [], [], []
    methods = ["Expression", *MODELS]
    for panel in ["native", *PANELS, "limited5000"]:
        mats = {}
        for i, method in enumerate(methods):
            name = panel if panel != "native" else ["hvg2000", "nativeGPT", "nativeGF"][i]
            if i == 0 and panel == "limited5000":
                name = "hvg5000"
            mats[method] = observed(method, name)
            for other in methods[:i]:
                overlap(other, method, mats[other], mats[method], panel)
        log("Verified retained genes", panel)
    pd.DataFrame(rows).drop_duplicates().to_csv(R / "token_audit.csv", index=False)
    pd.DataFrame(pairs).to_csv(R / "retained_overlap.csv", index=False)
    pd.concat(cells).drop_duplicates(["cell_id", "method", "panel"]).to_csv(
        R / "tokens_per_cell.csv.gz",
        compression={"method": "gzip", "compresslevel": 3, "mtime": 0},
        index=False,
    )
    log("Verified all panels and token identities")
