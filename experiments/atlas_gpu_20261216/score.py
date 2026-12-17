"""Detached local CPU evaluator. Graph and individual seed files are atomic checkpoints."""
import gc, time, json, os, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import igraph as ig
import louvain as lv
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from threadpoolctl import threadpool_limits
from plan import *
from geometry import geometry

def initialize():
    global obs,ids,cohorts,labels,draw_hash
    obs=pd.read_csv(R/'cells.csv',dtype=str,keep_default_na=False)
    ids=np.load(C/'cell_ids.npy')
    ordered(obs.cell_id.to_numpy(str),ids)
    assert digest(ids)==json.loads((R/'prepared.json').read_text())['cell_hash']
    cohorts={'full':np.arange(N)}
    for d in DRAWS:
        if d!='full':
            ix=np.load(R/'cohorts'/(d+'.npy'))
            assert len(ix)==round(N*.1) and np.all(np.diff(ix)>0)
            check=pd.read_csv(R/'cohorts'/(d+'.csv'),dtype=str,keep_default_na=False)
            ordered(check.cell_id.to_numpy(str),ids[ix])
            cohorts[d]=ix
    labels={d:pd.factorize(obs.celltype.iloc[ix],sort=True)[0] for d,ix in cohorts.items()}
    draw_hash={d:digest(ids[ix]) for d,ix in cohorts.items()}

def inputs(task):
    d,method,p=task
    m,_=job(task)
    path=matrix_file(m,p)
    ix=cohorts[d]
    if m=='Expression':
        x=sparse.load_npz(path)
        assert x.shape==(N,len(gene_list(p)))
        if d!='full':x=x[ix]
        x=x.toarray()
    else:
        with np.load(path) as z:
            meta=json.loads(str(z['metadata']))
            receipt=json.loads((ROOT/'received'/f'{m}_{p}.json').read_text())
            assert meta['cells_sha']==draw_hash['full'] and meta['input_sha']==receipt['input_sha']
            assert meta['panel']==p and meta['method']==m and meta['genes_sha']==panel_hash(p)
            x=z['embedding']
        if d!='full':x=x[ix]
    variance=None
    if method.endswith('PCA'):
        model=PCA(n_components=30,svd_solver='randomized',random_state=567,whiten=False,iterated_power=7)
        x=model.fit_transform(x.astype(np.float64))
        variance=float(model.explained_variance_ratio_.sum())
    return x,variance

def build(task):
    from umap.umap_ import fuzzy_simplicial_set
    start=time.monotonic()
    d,m,p=task
    n=len(cohorts[d])
    log('Geometry',tag(task),n,'cells')
    x,variance=inputs(task)
    def report(i,n):log('Distance rows',tag(task),i,'of',n)
    with threadpool_limits(limits=6 if n>200000 else 1,user_api='blas'):
        ix,dist,stats=geometry(x,obs.iloc[cohorts[d]],CFG['neighbors'],report if n>200000 else None)
    dim=x.shape[1]
    del x
    conn=fuzzy_simplicial_set(np.empty((n,1)),CFG['neighbors'],np.random.RandomState(0),'euclidean',
          knn_indices=ix,knn_dists=dist,return_dists=None)[0].tocsr()
    conn.eliminate_zeros()
    conn.sort_indices()
    src,dst=conn.nonzero()
    assert len(src)>n
    atomic(graph(task),lambda path:np.savez(path,src=src,dst=dst))
    dump(metric(task),dict(task=task,n=n,dim=dim,variance=variance,edges=len(src),seconds=time.monotonic()-start,
        cell_sha=draw_hash[d],genes_sha=panel_hash(p),genes=len(gene_list(p)),matrix_sha=sha(matrix_file(*job(task))),**stats))
    log('Graph complete',tag(task),round(time.monotonic()-start,1),'s')

def cluster(task,seed):
    start=time.monotonic()
    d,m,p=task
    with np.load(graph(task)) as z:
        edges=np.column_stack((z['src'],z['dst']))
    y=labels[d]
    g=ig.Graph(n=len(y),edges=edges,directed=True)
    del edges
    meta=json.loads(metric(task).read_text())
    assert g.ecount()==meta['edges'] and meta['cell_sha']==draw_hash[d]
    rows=[]
    for r in range(1,21):
        part=lv.find_partition(g,lv.RBConfigurationVertexPartition,resolution_parameter=r/10,seed=seed)
        pred=np.asarray(part.membership)
        nmi=normalized_mutual_info_score(y,pred,average_method='arithmetic')
        ari=adjusted_rand_score(y,pred)
        rows.append(dict(cohort=d,method=m,panel=p,cluster_seed=seed,resolution=r/10,n_clusters=len(part),
                         nmi=nmi,ari=ari,avg_bio=(nmi+ari+meta['cell_type_asw'])/3,matrix_sha=meta['matrix_sha']))
        del part
    data=pd.DataFrame(rows)
    data['seconds']=time.monotonic()-start
    atomic(grid(task,seed),lambda path:data.to_csv(path,index=False))
    log('Grid complete',tag(task),seed,round(time.monotonic()-start,1),'s')

def main():
    assert (R/'prepared.json').exists()
    initialize()
    slots,graphs={'pbmc12':(10,3),'pbmc95':(14,5),'immune':(24,7),'tabula':(24,7)}[KEY]
    completed={t for t in TASKS if metric(t).exists() and graph(t).exists()}
    grids={(t,s) for t in completed for s in SEEDS if grid(t,s).exists()}
    n_grids=len(TASKS)*len(SEEDS)
    log('Queue',KEY,len(TASKS),'graphs',n_grids,'seed grids, existing',len(completed),len(grids))
    pending={}
    queued=set()
    large=lambda t:t[0]=='full' and bool(CFG['draws'])
    def submit(fn,t,s):
        queued.add((t,s))
        future=pool.submit(fn,t) if s is None else pool.submit(fn,t,s)
        pending[future]=(t,s)
    ctx=mp.get_context('fork')
    with ProcessPoolExecutor(slots,mp_context=ctx) as pool:
        while len(grids)<n_grids:
            for f in [f for f in pending if f.done()]:
                t,s=pending.pop(f)
                queued.remove((t,s))
                f.result()
                if s is None:completed.add(t)
                else:grids.add((t,s))
            builds=[t for t,s in queued if s is None]
            for t in TASKS:
                if len(builds)>=graphs or len(pending)>=slots:break
                if t in completed or (t,None) in queued or not available(t):continue
                if large(t) and any(large(a) for a in builds):continue
                submit(build,t,None)
                builds.append(t)
            for t in TASKS:
                if len(pending)>=slots:break
                if t not in completed:continue
                for s in SEEDS:
                    if len(pending)>=slots:break
                    if (t,s) in grids or (t,s) in queued:continue
                    if large(t) and sum(large(a) and b is not None for a,b in queued)>=4:break
                    submit(cluster,t,s)
            if pending:
                wait(pending,timeout=10,return_when=FIRST_COMPLETED)
            elif len(grids)<n_grids:
                if (BASE/'logs/errors.log').exists() and ('Transfer or GPU failed for '+KEY) in (BASE/'logs/errors.log').read_text():
                    raise RuntimeError('GPU input unavailable. Restart bridge after checking logs.')
                time.sleep(8)
    assert len(completed)==len(TASKS) and len(grids)==n_grids
    dump(R/'scored.json',dict(graphs=len(completed),grids=len(grids),cells=N))
    log('All scoring complete',KEY)
if __name__=='__main__':main()
