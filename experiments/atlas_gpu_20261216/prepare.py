"""Full-library CPU preparation. Derive the comparison cohort before any scoring."""
import json, pickle, time, gc
import h5py, anndata as ad, scanpy as sc
import numpy as np, pandas as pd
from scipy import sparse
from common import *
from dataset_io import column
from matched import matched
from encoder import CHECKPOINT_SHA256,FILE_SHA256

def read_csr(a):
    x=sparse.csr_matrix((a['data'][:],a['indices'][:],a['indptr'][:]),shape=tuple(a.attrs['shape']),dtype=np.float32)
    x.sum_duplicates()
    x.eliminate_zeros()
    x.sort_indices()
    assert np.isfinite(x.data).all() and x.data.min()>0
    return x

def sample(obs,rep):
    # Largest remainder allocation within type and batch. Rescue types missing from the draw.
    rng=np.random.default_rng([567,rep])
    groups=obs.groupby(['celltype','batch'],observed=True,sort=True).indices
    blocks=list(groups.values())
    target=round(.1*len(obs))
    exact=np.array([len(rows)*target/len(obs) for rows in blocks])
    sizes=np.floor(exact).astype(int)
    order=np.argsort(-(exact-sizes+rng.random(len(sizes))*1.e-9))
    sizes[order[:target-sizes.sum()]]+=1
    labels=np.array([key[0] for key in groups])
    for typ in np.unique(labels):
        idx=np.flatnonzero(labels==typ)
        if not sizes[idx].sum():
            give=sizes.argmax()
            assert sizes[give]>1
            sizes[give]-=1
            sizes[rng.choice(idx,p=exact[idx]/exact[idx].sum())]+=1
    ix=np.sort(np.concatenate([rng.choice(block,n,replace=False) for block,n in zip(blocks,sizes)]))
    assert len(np.unique(ix))==target and obs.iloc[ix].celltype.nunique()==obs.celltype.nunique()
    return ix

def main():
    if (R/'prepared.json').exists():return
    path=SOURCE/CFG['file']
    log('Checking inputs',path)
    assert sha(path)==CFG['data_sha256']
    for loc, hashes in [("model", FILE_SHA256), ("scgpt", CHECKPOINT_SHA256)]:
        for file, h in hashes.items():
            assert sha(DATA / loc / file) == h, file
    vocab = json.loads((DATA / "scgpt/vocab.json").read_text())
    d, m, t = [
        pickle.loads((DATA / "model" / (k + ".pkl")).read_bytes())
        for k in ["gene_name_id_dict", "gene_median_dictionary", "token_dictionary"]
    ]
    with h5py.File(path) as f:
        g=f['obs']
        ids=column(g,'_index').astype(str)
        batch=column(g,CFG['batch']) if CFG['batch'] else np.repeat('single',len(ids))
        tech=batch
        if KEY=='tabula':
            tech=column(g,'method')
            batch=np.array([f'{d}/{a}' for d,a in zip(batch,tech)])
        if KEY=='immune': tech=column(g,'Chemistry')
        obs=pd.DataFrame(dict(cell_id=ids,celltype=column(g,CFG['label']),batch=batch,tech=tech))
        genes=column(f['var'],'gene_symbols' if KEY=='pbmc12' else '_index').astype(str)
        counts=read_csr(f[CFG['layer']])
    assert counts.shape==(CFG['cells'],CFG['genes']) and len(set(genes))==len(genes)
    ordered(ids,ids)
    qc=np.diff(counts.indptr)>=10
    if not qc.all():counts=counts[qc]
    exclusions=[pd.DataFrame({'cell_id':ids[~qc],'reason':'QC fewer than 10 genes'})]
    obs=obs.loc[qc].reset_index(drop=True)
    log('Loaded',counts.shape,counts.nnz,obs.nunique().to_dict())
    in_vocab = np.array([g in vocab for g in genes])
    var = pd.DataFrame(index=genes)
    var["ensembl"] = [d.get(g) for g in genes]
    var["scgpt_id"] = [vocab.get(g, -1) for g in genes]
    var["geneformer_id"] = [t.get(e, -1) if e in m else -1 for e in var.ensembl]
    var["gene_median"] = [m.get(e, np.nan) for e in var.ensembl]
    var["unique_ensembl"] = ~var.ensembl.duplicated(keep=False) & var.ensembl.notna()
    var['cells']=np.bincount(counts.indices,minlength=len(genes))
    var["in_geneformer"] = (var.cells >= 10) & (var.geneformer_id >= 0)
    var["shared"] = var.in_geneformer & in_vocab & var.unique_ensembl
    var.to_csv(R / "vocabulary.csv", index_label="gene")
    write_panel("nativeGF", genes[var.in_geneformer])
    b=ad.AnnData(X=counts[:,var.cells.values>=10],var=var.loc[var.cells>=10].copy())
    sc.pp.normalize_total(b, target_sum=10000)
    sc.pp.log1p(b)
    sc.pp.highly_variable_genes(b, n_top_genes=2000, flavor="seurat")
    c=b
    names=c.var_names.to_numpy(str)
    rank=np.lexsort((names,-c.var.dispersions_norm.fillna(-np.inf).to_numpy()))
    assert len(rank)>=max(SIZES) and np.isfinite(c.var.dispersions_norm.values[rank[:max(SIZES)]]).all()
    mean=c.X.mean(axis=0).A1
    det=c.var.cells.to_numpy()/len(obs)
    assert var.shared.sum()>=2000
    write_panel('common2000',names[rank[c.var.shared.to_numpy()[rank]][:2000]])
    if 5000 in SIZES: write_panel('limited5000',names[rank[:5000]])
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
    hvg_mismatch=len(set(names[rank[:2000]])^set(c.var_names[c.var.highly_variable]))
    # Store expression sparsely in the original gene order. Only requested columns are read for a score.
    expr=c.X
    del b,c
    if CFG['layer']=='X':raw=counts
    else:
        with h5py.File(path) as f:raw=read_csr(f['X'])
        if not qc.all():raw=raw[qc]
    s=ad.AnnData(X=raw[:,in_vocab],var=var[in_vocab].copy())
    del raw
    sc.pp.filter_genes(s,min_counts=3)
    log('scGPT native ranking',s.shape)
    for span in [0.3,0.4,0.6,0.8,1.0]:
        try:
            sc.pp.highly_variable_genes(s,flavor='seurat_v3',span=span,n_top_genes=1200,subset=False)
            break
        except ValueError:
            if span==1:raise
    native=s.var_names[s.var.highly_variable].to_numpy(str)
    assert len(native)==1200
    write_panel('nativeGPT',native)
    write_panel('gptLibrary',s.var_names)
    library=var.index.get_indexer(s.var_names)
    del s
    gc.collect()
    valid=np.ones(len(obs),bool)
    support={'scGPT':var.index.isin(genes[library]),'Geneformer':var.in_geneformer.values}
    panels=[]
    for method,panel in GPU_JOBS:
        idx=var.index.get_indexer(gene_list(panel))
        assert idx.min()>=0
        k=idx[support[method][idx]]
        assert len(k)>0
        n=np.diff(counts[:,k].indptr)
        valid&=n>0
        if not n.all():
            exclusions.append(pd.DataFrame(dict(cell_id=obs.cell_id.values[n==0],reason=method+'_'+panel)))
        panels.append(dict(method=method,panel=panel,candidates=len(idx),recognized=len(k),empty=int((n==0).sum()),
                           hvg2000_overlap=len(set(genes[k])&set(gene_list('hvg2000')))))
    pd.DataFrame(panels).to_csv(R/'panel_coverage.csv',index=False)
    pd.concat(exclusions).to_csv(R/'exclusions.csv',index=False)
    obs=obs.loc[valid].reset_index(drop=True)
    ids=obs.cell_id.to_numpy(str)
    ordered(ids,ids)
    obs.to_csv(R/'cells.csv',index=False)
    np.save(C/'cell_ids.npy',ids)
    log('Paired cells',len(obs),'excluded',len(qc)-len(obs))
    for rep in range(1,CFG['draws']+1):
        ix=sample(obs,rep)
        np.save(R/'cohorts'/f'draw{rep:02d}.npy',ix)
        obs.iloc[ix].to_csv(R/'cohorts'/f'draw{rep:02d}.csv',index=False)
    if not valid.all():
        counts=counts[valid]
        expr=expr[valid]
    sparse.save_npz(C/'expression.npz',expr,compressed=False)
    for panel in PANELS:
        idx=pd.Index(names).get_indexer(gene_list(panel))
        assert idx.min()>=0
        sparse.save_npz(C/'embeddings'/('Expression_'+panel+'.npz'),expr[:,idx],compressed=False)
    del expr
    sparse.save_npz(C/'counts.npz',counts,compressed=False)
    np.save(C/'totals.npy',counts.sum(1).A1)
    gpt=ad.AnnData(X=counts[:,library])
    sc.pp.normalize_total(gpt,target_sum=10000)
    sc.pp.log1p(gpt)
    sparse.save_npz(C/'gpt.npz',gpt.X,compressed=False)
    dump(R/'prepared.json',dict(dataset=KEY,source_cells=len(qc),genes=len(genes),QC_genes=len(names),cells=len(obs),excluded=len(qc)-len(obs),
          library_size=len(library),native_gpt_span=span,native_GF=len(gene_list('nativeGF')),native_hvg_overlap=len(set(native)&set(gene_list('hvg2000'))),
          shared=int(var.shared.sum()),scanpy_top2000_symmetric_difference=hvg_mismatch,cell_hash=digest(ids),design_sha=sha(ROOT/'design.json'),source_sha=CFG['data_sha256']))
    log('Prepared',KEY)
if __name__=='__main__':main()
