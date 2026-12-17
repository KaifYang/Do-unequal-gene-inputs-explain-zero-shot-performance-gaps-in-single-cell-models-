import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
KEY=os.environ["RUN_DATASET"]
assert KEY in ("pbmc12","pbmc95","immune","tabula")
ROOT=BASE/KEY
DATA = BASE.parent / "zero_shot_experiments/data"
SOURCE = BASE.parent / "datasets/js2"
R = ROOT / "results"
C = ROOT / "cache"
P = R / "panels"
CFG = json.loads((ROOT / "design.json").read_text())
SEEDS = CFG["seeds"]
MODELS = ["scGPT", "Geneformer"]
SIZES = CFG["counts"]
PANELS = (["hvg2000","hvg1000"] + [f"random{s}" for s in SEEDS]
          + [f"added{s}" for s in SEEDS] + ["hvg500","hvg5000","hvg1500","hvg3000","common2000"])
if 5000 not in SIZES: PANELS.remove("hvg5000")
NATIVE = [("scGPT", "nativeGPT"), ("Geneformer", "nativeGF")]
GPU_JOBS = NATIVE + [(m,p) for p in PANELS[:-1] + (["limited5000"] if 5000 in SIZES else []) + ["common2000"] for m in MODELS]
EXPR_JOBS = [("Expression", p) for p in PANELS]
ALL_JOBS = EXPR_JOBS + GPU_JOBS
PRIMARY = ["hvg1000"]+[f"random{s}" for s in SEEDS]
N = len(np.load(C/"cell_ids.npy",mmap_mode="r")) if (C/"cell_ids.npy").exists() else CFG["cells"]


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(a):
    return hashlib.sha256("\n".join(map(str, a)).encode()).hexdigest()


def log(*args):
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), *args, flush=True)


def atomic(path, writer):
    tmp = path.with_name(f".{os.getpid()}." + path.name)
    writer(tmp)
    tmp.replace(path)


def dump(path, values):
    atomic(path, lambda p: p.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n"))


def ordered(ids, expected):
    if not np.array_equal(ids, expected) or len(np.unique(ids)) != len(ids):
        raise ValueError("Duplicated, reordered or missing cells")


def gene_list(panel):
    return (P / (panel + ".txt")).read_text().splitlines()


def panel_hash(panel):
    return digest(gene_list(panel))


def write_panel(panel, genes):
    assert len(set(genes)) == len(genes)
    (P / (panel + ".txt")).write_text("\n".join(genes) + "\n")


def matrix_file(method, panel):
    return C / "embeddings" / f"{method}_{panel}.npz"


def save_matrix(method, panel, x, ids, meta):
    assert len(ids) == len(x) == N and np.isfinite(x).all()
    meta = dict(
        meta,
        panel=panel,
        method=method,
        genes_sha=panel_hash(panel),
        cells_sha=digest(ids),
        design=sha(ROOT / "design.json"),
    )
    atomic(
        matrix_file(method, panel),
        lambda p: np.savez(p, cell_ids=ids, embedding=x, metadata=json.dumps(meta)),
    )


def load_matrix(method, panel, ids):
    with np.load(matrix_file(method, panel)) as f:
        ordered(f["cell_ids"], ids)
        meta = json.loads(str(f["metadata"]))
        assert (
            meta["genes_sha"] == panel_hash(panel)
            and meta["method"] == method
            and meta["panel"] == panel
            and meta["design"] == sha(ROOT / "design.json")
        )
        x = f["embedding"]
    assert np.isfinite(x).all() and len(x) == len(ids)
    return x, meta



