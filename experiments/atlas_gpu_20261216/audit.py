"""Verify pairing, panel membership, token retention, cutoffs and eligibility."""
from itertools import combinations
import pandas as pd
from scipy import sparse
from plan import *

def save(name,rows):
    frame=pd.DataFrame(rows)
    atomic(R/(name+'.csv'),lambda f:frame.to_csv(f,index=False,float_format='%.12g'))
    return frame
def validate_design():
    rank = pd.read_csv(R / "rank.csv", keep_default_na=False).gene.tolist()
    assert len(set(rank)) == len(rank) == json.loads((R / "prepared.json").read_text())["QC_genes"]
    for k in SIZES:
        assert rank[:k] == gene_list(f"hvg{k}")
    if 5000 in SIZES: assert rank[:5000] == gene_list("limited5000")
    voc = pd.read_csv(R / "vocabulary.csv", keep_default_na=False, index_col=0)
    shared = set(voc.index[voc.shared])
    assert [g for g in rank if g in shared][:2000] == gene_list("common2000")
    matching = pd.read_csv(R / "matches.csv", keep_default_na=False)
    overlaps = []
    for kind, lo in [("random", 0), ("added", 1000)]:
        draws = {}
        for seed in SEEDS:
            panel = f"{kind}{seed}"
            selected = gene_list(panel)
            assert selected[:lo] == rank[:lo]
            draw = selected[lo:]
            assert len(set(draw)) == len(draw) == 1000 and not set(draw) & set(rank[: lo + 1000])
            assert set(draw) <= set(rank)
            match = matching.loc[matching.panel == panel]
            assert match.control.to_list() == draw and match.hvg.to_list() == rank[lo : lo + 1000]
            draws[seed] = set(draw)
        for i, j in combinations(SEEDS, 2):
            n = len(draws[i] & draws[j])
            assert n < 1000
            overlaps.append(dict(family=kind, first=i, second=j, intersection=n, jaccard=n / (2000 - n)))
    save("draw_overlaps", overlaps)
    overlap = []
    for a, b in combinations(["nativeGPT", "nativeGF", "hvg2000", "common2000"], 2):
        sa, sb = set(gene_list(a)), set(gene_list(b))
        n = len(sa & sb)
        overlap.append(
            dict(
                first=a,
                second=b,
                n_first=len(sa),
                n_second=len(sb),
                intersection=n,
                fraction_first=n / len(sa),
                fraction_second=n / len(sb),
                jaccard=n / len(sa | sb),
            )
        )
    save("panel_overlap", overlap)


def main():
    validate_design()
    prepared=json.loads((R/'prepared.json').read_text())
    assert prepared['cells']==N and prepared['design_sha']==sha(ROOT/'design.json')
    obs=pd.read_csv(R/'cells.csv',dtype=str,keep_default_na=False)
    ids=np.load(C/'cell_ids.npy')
    ordered(obs.cell_id.to_numpy(str),ids)
    assert digest(ids)==prepared['cell_hash']
    cover=pd.read_csv(R/'panel_coverage.csv').set_index(['method','panel'])
    var=pd.read_csv(R/'vocabulary.csv',index_col=0,keep_default_na=False)
    cls=json.loads((DATA/'scgpt/vocab.json').read_text())['<cls>']
    rows=[]
    subgroups=[('all',slice(None)),*obs.groupby('tech',observed=True).indices.items()]
    for m,p in ALL_JOBS:
        genes=gene_list(p)
        ng=len(genes)
        if m=='Expression':
            x=sparse.load_npz(matrix_file(m,p))
            assert x.shape==(N,ng) and x.data.min()>0
            before=keep=np.diff(x.indptr)
            recognized=ng
            del x
        else:
            path=C/'inputs'/f'{m}_{p}.npz'
            check=json.loads((ROOT/'ready'/f'{m}_{p}.json').read_text())
            assert sha(path)==check['sha']
            gpt=m=='scGPT'
            with np.load(path) as z:
                ordered(z['cell_ids'],ids)
                assert str(z['genes_sha'])==panel_hash(p) and str(z['design'])==prepared['design_sha']
                off=z['offset']
                keep=np.diff(off)-int(gpt)
                before=z['expressed']
                cap=512 if p=='limited5000' else (1199 if gpt else 2048)
                assert len(keep)==N and np.array_equal(keep,np.minimum(before,cap))
                recognized=int(cover.loc[(m,p),'recognized'])
                code=z['tokens']
                assert len(code)==off[-1]
                selected=var.loc[genes]
                if gpt:
                    selected=selected.loc[selected.index.isin(gene_list('gptLibrary'))]
                    assert np.all(code[off[:-1]]==cls)
                    allowed=np.r_[selected.scgpt_id.to_numpy(),cls]
                else:
                    selected=selected.loc[selected.in_geneformer]
                    allowed=selected.geneformer_id.to_numpy()
                assert len(selected)==recognized
                for i in range(0,len(code),5000000):
                    assert np.isin(code[i:i+5000000],allowed).all()
                del code
        assert keep.min()>0
        clipped=before>keep
        if ng<=1000:assert not clipped.any()
        for tech,ix in subgroups:
            q=keep[ix]
            row=dict(method=m,panel=p,tech=tech,cells=len(q),candidates=ng,recognized=recognized,
                     coverage=recognized/ng,clipped_cells=int(clipped[ix].sum()),clipped_fraction=float(clipped[ix].mean()),
                     min_retained=int(q.min()))
            for kind,v in [('supported_expressed',before[ix]),('retained',q)]:
                for cent in [10,25,50,75,90]:row[f'{kind}_p{cent}']=float(np.percentile(v,cent))
            rows.append(row)
        log('Audited',m,p)
    frame=save('token_audit',rows)
    assert len(frame[frame.tech=='all'])==len(ALL_JOBS)
    dump(R/'audited.json',dict(verified=len(ALL_JOBS),n=N,sha=sha(R/'token_audit.csv')))
if __name__=='__main__':main()
