"""Generate all token streams independently from the full-library matrices."""

import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import sparse

from common import (
    CFG,
    DATA,
    GPU_JOBS,
    ROOT,
    C,
    R,
    atomic,
    gene_list,
    log,
    ordered,
    panel_hash,
    sha,
)


def inp(method, panel):
    return C / "inputs" / f"{method}_{panel}.npz"


def load_inputs(method, panel, ids):
    with np.load(inp(method, panel)) as z:
        ordered(z["cell_ids"], ids)
        assert str(z["genes_sha"]) == panel_hash(panel) and str(z["design"]) == sha(ROOT / "design.json")
        return z["offset"], z["tokens"], z["values"], z["expressed"]


def bin_values(x, rng):
    edges = np.quantile(x, np.linspace(0, 1, 50))
    left = np.digitize(x, edges)
    right = np.digitize(x, edges, right=True)
    return np.ceil(rng.rand(len(x)) * (right - left) + left).astype("int16")


def prepare_tokens(job):
    method, panel = job
    start = time.time()
    if inp(*job).exists():
        load_inputs(*job, ids)
        return
    isgpt = method == "scGPT"
    selected = gene_list(panel)
    # Retain original data-column ordering before tokenization (independent of ranking).
    source = library if isgpt else var.index
    genes = source[source.isin(selected)]
    if not isgpt:
        genes = genes[var.loc[genes, "in_geneformer"].to_numpy()]
    assert set(genes) <= set(selected)
    cap = CFG["lower_gene_cap"] if panel == "limited5000" else (1199 if isgpt else 2048)
    x = (gpt if isgpt else counts)[:, source.get_indexer(genes)].tocsr()
    x.sort_indices()
    n = np.diff(x.indptr)
    assert n.min() > 0, (panel, ids[n == 0])
    rng = np.random.RandomState(CFG["tokenizer_seed"])
    if isgpt:
        code = var.loc[genes, "scgpt_id"].to_numpy(np.int32)
        values = np.empty(x.nnz, dtype="int16")
        for lo, hi in zip(x.indptr[:-1], x.indptr[1:]):
            values[lo:hi] = bin_values(x.data[lo:hi], rng)
        assert values.min() >= 1 and values.max() <= 50
        offset = np.r_[0, np.cumsum(np.minimum(n, cap) + 1)]
        tokens = np.empty(offset[-1], np.int32)
        vals = np.zeros_like(tokens, dtype="int16")
        for i, (lo, hi) in enumerate(zip(x.indptr[:-1], x.indptr[1:])):
            k = slice(lo, hi) if hi - lo <= cap else lo + rng.choice(hi - lo, cap, replace=False)
            sl = slice(offset[i] + 1, offset[i + 1])
            tokens[offset[i]] = cls
            tokens[sl] = code[x.indices[k]]
            vals[sl] = values[k]
        assert np.all(tokens[offset[:-1]] == cls) and np.isin(tokens, np.r_[code, cls]).all()
    else:
        code = var.loc[genes, "geneformer_id"].to_numpy(np.int32)
        med = var.loc[genes, "gene_median"].to_numpy()
        assert np.isfinite(med).all() and med.min() > 0
        offset = np.r_[0, np.cumsum(np.minimum(n, cap))]
        tokens = np.empty(offset[-1], np.int32)
        vals = np.array([], dtype="int16")
        for i, (lo, hi) in enumerate(zip(x.indptr[:-1], x.indptr[1:])):
            j = x.indices[lo:hi]
            ranks = x.data[lo:hi].astype(float) / totals[i] * 10000 / med[j]
            tokens[offset[i] : offset[i + 1]] = code[j[np.argsort(-ranks)[:cap]]]
        assert np.isin(tokens, code).all()
    assert code.min() >= 0 and np.diff(offset).max() <= (1200 if isgpt else 2048)
    atomic(
        inp(*job),
        lambda p: np.savez(
            p,
            cell_ids=ids,
            genes_sha=panel_hash(panel),
            design=sha(ROOT / "design.json"),
            offset=offset,
            tokens=tokens,
            values=vals,
            expressed=n,
        ),
    )
    log(
        "Tokens",
        method,
        panel,
        "expressed",
        np.percentile(n, [0, 50, 100]),
        "seconds",
        round(time.time() - start, 2),
    )


if __name__ == "__main__":
    import multiprocessing as mp

    ids = pd.read_csv(R / "cells.csv").cell_id.to_numpy(str)
    var = pd.read_csv(
        R / "vocabulary.csv",
        index_col=0,
        float_precision="round_trip",
        keep_default_na=False,
        na_values={"gene_median": [""]},
    )
    gpt = sparse.load_npz(C / "gpt.npz")
    library = pd.Index(gene_list("gptLibrary"))
    counts = sparse.load_npz(C / "counts.npz")
    totals = np.load(C / "totals.npy")
    cls = json.loads((DATA / "scgpt/vocab.json").read_text())["<cls>"]
    jobs = sorted(GPU_JOBS, key=lambda j: j[1] not in ("hvg1000", "hvg5000"))
    with ProcessPoolExecutor(10, mp_context=mp.get_context("fork")) as pool:
        list(pool.map(prepare_tokens, jobs))
    log("All token streams ready")
