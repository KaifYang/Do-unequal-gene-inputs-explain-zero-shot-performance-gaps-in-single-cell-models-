"""Freeze the full cohort, log-expression baseline, nested gene lists and matched controls."""

import json
import pickle
import time

import numpy as np
import pandas as pd
from scipy import sparse

from common import (
    CFG,
    DATA,
    PANELS,
    SEEDS,
    SIZES,
    C,
    N,
    P,
    R,
    SOURCE,
    dump,
    gene_list,
    log,
    ordered,
    panel_hash,
    save_matrix,
    sha,
    write_panel,
)
from encoder import FILE_SHA256, CHECKPOINT_SHA256


def matched(mean, det, ranking, seed, start, n=1000):
    z = np.column_stack([mean, det]).astype(float)
    z = (z - z.mean(0)) / z.std(0)
    bins = np.column_stack([pd.qcut(v, 5, labels=False) for v in (mean, det)])
    group = bins[:, 0] * 5 + bins[:, 1]
    target = ranking[start : start + n]
    avail = np.ones(len(z), bool)
    avail[ranking[: start + n]] = False
    rng = np.random.default_rng([seed, start])
    pool = [np.where(avail & (group == g))[0] for g in range(25)]
    assigned = {}
    deficit = []
    for g in range(25):
        ii = target[group[target] == g]
        if not len(ii):
            continue
        jj = pool[g]
        if not len(jj):
            deficit.extend(ii)
            continue
        d = ((z[ii, None] - z[jj]) ** 2).sum(2)
        for r in np.argsort(-d.min(axis=1), kind="stable"):
            candidates = np.where(avail[jj])[0]
            if not len(candidates):
                deficit.append(ii[r])
                continue
            k = min(len(candidates), 10)
            top = candidates[np.argpartition(d[r, candidates], k - 1)[:k]]
            match = jj[rng.choice(top)]
            assigned[ii[r]] = match
            avail[match] = False
    for i in deficit:
        jj = np.where(avail)[0]
        dist = np.abs(bins[jj] - bins[i]).sum(1)
        jj = jj[dist == dist.min()]
        d = ((z[jj] - z[i]) ** 2).sum(1)
        k = min(10, len(jj))
        match = jj[rng.choice(np.argpartition(d, k - 1)[:k])]
        assigned[i] = match
        avail[match] = False
    ctrl = np.array([assigned[i] for i in target])
    assert len(set(ctrl)) == n and not set(ctrl) & set(target)
    return ctrl, group, group[ctrl] != group[target]


def main():
    import anndata as ad
    import scanpy as sc

    start = time.time()
    assert sha(SOURCE / CFG["file"]) == CFG["data_sha256"]
    for loc, hashes in [("model", FILE_SHA256), ("scgpt", CHECKPOINT_SHA256)]:
        for file, h in hashes.items():
            assert sha(DATA / loc / file) == h, file
    vocab = json.loads((DATA / "scgpt/vocab.json").read_text())
    d, m, t = [
        pickle.loads((DATA / "model" / (k + ".pkl")).read_bytes())
        for k in ["gene_name_id_dict", "gene_median_dictionary", "token_dictionary"]
    ]
    log("Verified data and checkpoint hashes")
    a = sc.read_h5ad(SOURCE / CFG["file"])
    ids = a.obs_names.to_numpy(str)
    ordered(ids, ids)
    assert len(ids) == N and a.var_names.is_unique
    obs = a.obs[["celltype", "tech", "batch"]].astype(str)
    obs.index.name = "cell_id"
    np.save(C / "cell_ids.npy", ids)
    assert obs.batch.nunique() == 6 and obs.celltype.nunique() == 14
    obs.to_csv(R / "cells.csv")
    counts = sparse.csr_matrix(a.layers["counts"], dtype="float32")
    counts.eliminate_zeros()
    counts.sort_indices()
    assert counts.data.min() > 0 and np.min(np.diff(counts.indptr)) >= 10
    genes = a.var_names.to_numpy(str)
    in_vocab = np.array([g in vocab for g in genes])
    var = pd.DataFrame(index=a.var_names)
    var["ensembl"] = [d.get(g) for g in genes]
    var["scgpt_id"] = [vocab.get(g, -1) for g in genes]
    var["geneformer_id"] = [t.get(e, -1) if e in m else -1 for e in var.ensembl]
    var["gene_median"] = [m.get(e, np.nan) for e in var.ensembl]
    var["unique_ensembl"] = ~var.ensembl.duplicated(keep=False) & var.ensembl.notna()
    var["cells"] = (counts > 0).sum(0).A1
    var["in_geneformer"] = (var.cells >= 10) & (var.geneformer_id >= 0)
    var["shared"] = var.in_geneformer & in_vocab & var.unique_ensembl
    var.to_csv(R / "vocabulary.csv", index_label="gene")
    write_panel("nativeGF", genes[var.in_geneformer])
    log("QC", a.shape, "pool", var.shared.sum())
    b = ad.AnnData(X=counts[:, var.cells.values >= 10].copy(), var=var.loc[var.cells >= 10].copy())
    sc.pp.normalize_total(b, target_sum=10000)
    sc.pp.log1p(b)
    sc.pp.highly_variable_genes(b, n_top_genes=2000, flavor="seurat")
    paper = b.var_names[b.var.highly_variable].to_numpy(str)
    c = b
    names = c.var_names.to_numpy(str)
    rank = np.lexsort((names, -c.var.dispersions_norm.fillna(-np.inf).to_numpy()))
    assert np.isfinite(c.var.dispersions_norm.values[rank[:5000]]).all()
    mean = c.X.mean(axis=0).A1
    det = (c.X > 0).mean(axis=0).A1
    assert len(paper) == 2000 and set(paper) == set(names[rank[:2000]])
    write_panel("common2000", names[rank[c.var.shared.to_numpy()[rank]][:2000]])
    write_panel("limited5000", names[rank[:5000]])
    for k in SIZES:
        write_panel(f"hvg{k}", names[rank[:k]])
    pairs = []
    balance = []
    for seed, start_rank in [(s, i) for i in (0, 1000) for s in SEEDS]:
        top = rank[start_rank : start_rank + 1000]
        ctrl, bins, mismatch = matched(mean, det, rank, seed, start_rank)
        assert not set(ctrl) & set(rank[: start_rank + 1000])
        panel = f"added{seed}" if start_rank else f"random{seed}"
        write_panel(panel, names[np.r_[rank[:start_rank], ctrl]])
        pairs.append(
            pd.DataFrame(
                dict(
                    panel=panel,
                    seed=seed,
                    hvg=names[top],
                    control=names[ctrl],
                    hvg_bin=bins[top],
                    control_bin=bins[ctrl],
                    neighbor=mismatch,
                )
            )
        )
        for key, val in [("mean_log_expression", mean), ("detection", det)]:
            u, v = val[top], val[ctrl]
            balance.append(
                dict(
                    panel=panel,
                    panel_seed=seed,
                    feature=key,
                    hvg_mean=u.mean(),
                    control_mean=v.mean(),
                    standardized_difference=(v.mean() - u.mean()) / np.sqrt((u.var() + v.var()) / 2),
                    outside_bin=mismatch.sum(),
                )
            )
    pd.concat(pairs).to_csv(R / "matches.csv", index=False)
    pd.DataFrame(balance).to_csv(R / "balance.csv", index=False)
    pd.DataFrame(
        dict(
            gene=names, mean_log=mean, detection=det, bin=bins, dispersion=c.var.dispersions_norm.values
        )
    ).iloc[rank].to_csv(R / "rank.csv", index=False)
    log("Matched controls", len(pairs))
    for panel in PANELS:
        gs = gene_list(panel)
        assert set(gs) <= set(names)
        save_matrix(
            "Expression",
            panel,
            c[:, gs].X.toarray(),
            ids,
            {"baseline": "log1p CP10K on full filtered library"},
        )
    del c, b
    # Match the released scGPT path. HVG selection runs on .X while log expression for bins comes from counts.
    s = ad.AnnData(X=sparse.csr_matrix(a.X)[:, in_vocab], var=var[in_vocab].copy())
    sc.pp.filter_genes(s, min_counts=3)
    sc.pp.highly_variable_genes(s, flavor="seurat_v3", n_top_genes=1200, subset=False)
    native = s.var_names[s.var.highly_variable].to_numpy(str)
    assert len(native) == 1200
    write_panel("nativeGPT", native)
    write_panel("gptLibrary", s.var_names)
    recognized = set(genes[in_vocab])
    for panel in PANELS:
        assert set(gene_list(panel)) & recognized <= set(s.var_names), panel
    log("All panel genes recognized by scGPT pass the minimum-count filter")
    gpt_lib = counts[:, a.var_names.get_indexer(s.var_names)].copy()
    sc.pp.normalize_total(gpt := ad.AnnData(X=gpt_lib), target_sum=10000)
    sc.pp.log1p(gpt)
    sparse.save_npz(C / "gpt.npz", gpt.X, compressed=False)
    sparse.save_npz(C / "counts.npz", counts, compressed=False)
    np.save(C / "totals.npy", counts.sum(1).A1)
    audit = dict(
        n_cells=N,
        n_input_genes=len(genes),
        n_qc=int((var.cells >= 10).sum()),
        n_common=int(var.shared.sum()),
        unmapped=int(var.ensembl.isna().sum()),
        ambiguous=int((var.ensembl.notna() & ~var.unique_ensembl).sum()),
        fraction_fractional=float(np.mean(np.abs(counts.data - np.rint(counts.data)) > 1e-6)),
        paper_scGPT_recognized=len(set(paper) & vocab.keys()),
        paper_GF_recognized=len(set(paper) & set(gene_list("nativeGF"))),
        paper_shared=len(set(paper) & set(gene_list("common2000"))),
        paper_retained=len(set(paper) & set(gene_list("hvg2000"))),
        paper_scGPT_native=len(set(paper) & set(native)),
        native_GF_scGPT_overlap=len(set(gene_list("nativeGF")) & set(native)),
        native_GPT_outside_qc=sum(var.loc[native, "cells"] < 10),
        n_excluded=0,
        seconds=time.time() - start,
        panels={
            p.stem: dict(n=len(gene_list(p.stem)), hash=panel_hash(p.stem)) for p in P.glob("*.txt")
        },
    )
    dump(R / "preparation.json", audit)
    log("Prepared", audit)


if __name__ == "__main__":
    main()
