"""Full-cohort exact distances, unwhitened PCA, UMAP graph, and 20-resolution Louvain."""

import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import igraph as ig
import louvain as lv
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from common import (
    CFG,
    ALL_JOBS,
    PRIMARY,
    save_matrix,
    SEEDS,
    C,
    N,
    R,
    atomic,
    dump,
    gene_list,
    load_matrix,
    log,
    matrix_file,
    ordered,
    panel_hash,
    sha,
)

NATIVE = [("Expression", "hvg2000"), ("scGPT", "nativeGPT"), ("Geneformer", "nativeGF")]
PCA_JOBS = [(m + "PCA", p) for m, p in ALL_JOBS if p in PRIMARY]
JOBS = ALL_JOBS + PCA_JOBS
DIR = C / "metrics"


def tag(job):
    return "_".join(job)


def metric(job):
    return DIR / (tag(job) + ".json")


def clusters(job, seed):
    return DIR / (tag(job) + f"_seed{seed}.csv")


def graphfile(job):
    return DIR / (tag(job) + "_knn.npz")


def silhouette_block(d, labels):
    _, y, counts = np.unique(labels, return_inverse=True, return_counts=True)
    sums = d @ np.eye(len(counts))[y]
    row = np.arange(len(y))
    own = counts[y] - 1
    within = sums[row, y] / np.maximum(own, 1)
    means = sums / counts
    means[row, y] = np.inf
    other = means.min(1)
    den = np.maximum(within, other)
    return np.divide(other - within, den, out=np.zeros(len(y)), where=(den > 0) & (own > 0))


def distances(x):
    a = np.asarray(x, dtype="float64", order="C")
    # Floating point cancellation is smallest after centering the matrix.
    a = a - a.mean(0)
    sq = np.einsum("ij,ij->i", a, a)
    d = a @ a.T
    d *= -2
    d += sq[None, :]
    d += sq[:, None]
    np.maximum(d, 0, out=d)
    np.sqrt(d, out=d)
    np.fill_diagonal(d, 0)
    return d


def geometry(d, obs):
    y = obs.celltype.values
    ct_asw = float((1 + silhouette_block(d, y).mean()) / 2)
    rows = []
    for typ in np.unique(y):
        idx = np.flatnonzero(y == typ)
        sub = d[np.ix_(idx, idx)]
        for key in ["batch", "tech"]:
            groups = obs[key].values[idx]
            ng = len(np.unique(groups))
            if 1 < ng < len(groups):
                v = float((1 - np.abs(silhouette_block(sub, groups))).mean())
                rows.append(dict(cell_type=typ, labels=key, asw=v, n=len(idx), batches=ng))
    return dict(
        cell_type_asw=ct_asw,
        batch_asw=float(np.mean([r["asw"] for r in rows if r["labels"] == "batch"])),
        tech_asw=float(np.mean([r["asw"] for r in rows if r["labels"] == "tech"])),
        by_type=rows,
    )


def neighbors(d, k):
    n = len(d)
    ix = np.empty((n, k), np.int32)
    dist = np.empty((n, k), np.float32)
    for i in range(0, n, 512):
        block = d[i : i + 512]
        r = np.arange(len(block))
        block[r, i + r] = -1
        top = np.argpartition(block, k - 1, axis=1)[:, :k]
        top = top[r[:, None], np.argsort(block[r[:, None], top], axis=1, kind="stable")]
        block[r, i + r] = 0
        ix[i : i + len(r)] = top
        dist[i : i + len(r)] = block[r[:, None], top]
    assert np.array_equal(ix[:, 0], np.arange(n))
    return ix, dist


def build(job):
    from umap.umap_ import fuzzy_simplicial_set

    start = time.time()
    method, panel = job
    x, meta = load_matrix(method, panel, ids)
    log("Geometry start", tag(job))
    d = distances(x)
    raw = geometry(d, obs)
    ix, dist = neighbors(d, CFG["neighbors"])
    del d
    conn = fuzzy_simplicial_set(
        np.empty((N, 1)),
        CFG["neighbors"],
        np.random.RandomState(0),
        "euclidean",
        knn_indices=ix,
        knn_dists=dist,
        return_dists=None,
    )[0].tocsr()
    conn.eliminate_zeros()
    conn.sort_indices()
    src, dst = conn.nonzero()
    atomic(graphfile(job), lambda p: np.savez(p, src=src, dst=dst))
    log("Graph ready", tag(job), "edges", len(src), "seconds", round(time.time() - start, 2))
    if job in ALL_JOBS and panel in PRIMARY:
        pca = PCA(
            n_components=30, svd_solver="randomized", random_state=567, whiten=False, iterated_power=7
        )
        pcs = pca.fit_transform(x.astype(float))
        save_matrix(
            method + "PCA",
            panel,
            pcs,
            ids,
            dict(parent_sha=sha(matrix_file(*job)), variance=float(pca.explained_variance_ratio_.sum())),
        )
    details = dict(
        method=method,
        panel=panel,
        n=N,
        dimensions=x.shape[1],
        count=len(gene_list(panel)),
        genes_sha=panel_hash(panel),
        matrix_sha=sha(matrix_file(*job)),
        native=raw,
        variance=meta.get("variance"),
        seconds=time.time() - start,
        edges=len(src),
    )
    dump(metric(job), details)
    log("Geometry done", tag(job), round(time.time() - start, 2), "s")


def cluster(job, seed):
    start = time.time()
    with np.load(graphfile(job)) as z:
        edges = np.column_stack((z["src"], z["dst"]))
    graph = ig.Graph(n=len(ids), edges=edges, directed=True)
    y = pd.factorize(obs.celltype, sort=True)[0]
    rows = []
    for r in range(1, 21):
        res = r / 10
        part = lv.find_partition(
            graph, lv.RBConfigurationVertexPartition, resolution_parameter=res, seed=seed
        )
        pred = np.asarray(part.membership)
        nmi = normalized_mutual_info_score(y, pred, average_method="arithmetic")
        ari = adjusted_rand_score(y, pred)
        rows.append(
            dict(
                method=job[0],
                panel=job[1],
                cluster_seed=seed,
                resolution=res,
                n_clusters=len(part),
                nmi=nmi,
                ari=ari,
            )
        )
    grid = pd.DataFrame(rows)
    grid["matrix_sha"] = json.loads(metric(job).read_text())["matrix_sha"]
    grid["seconds"] = time.time() - start
    atomic(clusters(job, seed), lambda p: grid.to_csv(p, index=False))
    log("Clustering done", tag(job), seed, round(time.time() - start, 2), "s")


def initialize():
    global obs, ids
    obs = pd.read_csv(R / "cells.csv")
    ids = obs.cell_id.to_numpy(str)
    ordered(ids, ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=18)
    ap.add_argument("--geometry", type=int, default=5)

    opt = ap.parse_args()

    initialize()
    # Geometry and clustering jobs run in separate single-threaded worker processes.
    log("Scoring start", len(JOBS), "matrices")
    started = set()
    scored = set()
    pending = {}
    start = time.time()
    with ProcessPoolExecutor(opt.workers, mp_context=mp.get_context("fork")) as pool:
        while len(scored) < len(JOBS) * len(SEEDS) or len(started) < len(JOBS) or pending:
            for f in [f for f in pending if f.done()]:
                f.result()
                del pending[f]
            for job in JOBS:
                if job in started or not matrix_file(*job).exists():
                    continue
                if metric(job).exists() and graphfile(job).exists():
                    assert json.loads(metric(job).read_text())["matrix_sha"] == sha(matrix_file(*job))
                    started.add(job)
                elif (
                    sum(v == "geometry" for v in pending.values()) < opt.geometry
                    and len(pending) < opt.workers
                ):
                    pending[pool.submit(build, job)] = "geometry"
                    started.add(job)
            for job in JOBS:
                if job not in started or not metric(job).exists() or not graphfile(job).exists():
                    continue
                for seed in SEEDS:
                    if (job, seed) in scored:
                        continue
                    if not clusters(job, seed).exists():
                        if len(pending) >= opt.workers:
                            break
                        pending[pool.submit(cluster, job, seed)] = "cluster"
                    scored.add((job, seed))
            if pending:
                wait(pending, return_when=FIRST_COMPLETED, timeout=2)
            elif len(scored) < len(JOBS) * len(SEEDS):
                if time.time() - start > 14400:
                    raise TimeoutError("Check missing matrices in inference log")
                time.sleep(3)
    log("Scoring complete", time.time() - start)


if __name__ == "__main__":
    main()
