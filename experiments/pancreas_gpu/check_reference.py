"""Validate the implementation against Scanpy, with a separate default-graph E0 run."""

import json

import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from common import N, R, load_matrix, log
from evaluate import NATIVE, clusters, graphfile, metric


def score(a, labels, res, seed):
    sc.tl.louvain(a, resolution=res, random_state=seed, directed=True, use_weights=False)
    labels_pred = a.obs["louvain"].to_numpy()
    return dict(
        nmi=normalized_mutual_info_score(labels, labels_pred, average_method="arithmetic"),
        ari=adjusted_rand_score(labels, labels_pred),
        resolution=res,
        clusters=len(set(labels_pred)),
    )


def check(job, obs):
    ids = obs.cell_id.to_numpy(str)
    x, _ = load_matrix(*job, ids)
    labels = obs.celltype.to_numpy()
    a = sc.AnnData(np.zeros((len(x), 1), np.float32))
    a.obsm["expression_or_embedding"] = x
    with np.load(graphfile(job)) as z:
        g = sparse.csr_matrix((np.ones(len(z["src"])), (z["src"], z["dst"])), shape=(N, N))
    a.obsp["connectivities"] = g
    a.uns["neighbors"] = {
        "connectivities_key": "connectivities",
        "distances_key": "distances",
        "params": {"n_neighbors": 15},
    }
    grid = pd.read_csv(clusters(job, 17))
    for res in (1.0, 0.1):
        ref = score(a, labels, res, 17)
        row = grid[grid.resolution == res].iloc[0]
        np.testing.assert_allclose(
            [ref["nmi"], ref["ari"], ref["clusters"]], [row.nmi, row.ari, row.n_clusters], atol=1e-10
        )
    log("Validated cached graph against sc.tl.louvain", job)
    # Keep the default PyNNDescent settings, adapting its newer csr_array to Scanpy's csr_matrix API.
    from unittest.mock import patch

    from pynndescent import PyNNDescentTransformer

    original = PyNNDescentTransformer.fit_transform

    def compatible(transformer, *args, **kwargs):
        return sparse.csr_matrix(original(transformer, *args, **kwargs))

    with patch.object(PyNNDescentTransformer, "fit_transform", compatible):
        sc.pp.neighbors(
            a, use_rep="expression_or_embedding", n_neighbors=15, metric="euclidean", random_state=0
        )
    candidates = [score(a, labels, i / 10, 0) for i in range(1, 21)]
    best = max(candidates, key=lambda q: q["nmi"])
    asw = json.loads(metric(job).read_text())["native"]["cell_type_asw"]
    s = dict(
        method=job[0],
        panel=job[1],
        graph="Scanpy default",
        seed=0,
        cell_type_asw=asw,
        avg_bio=(best["nmi"] + best["ari"] + asw) / 3,
        **best,
    )
    log("Default graph check", s)
    return s


if __name__ == "__main__":
    sc.settings.n_jobs = 1
    obs = pd.read_csv(R / "cells.csv")
    pd.DataFrame([check(job, obs) for job in NATIVE]).to_csv(R / "scanpy_reference.csv", index=False)
