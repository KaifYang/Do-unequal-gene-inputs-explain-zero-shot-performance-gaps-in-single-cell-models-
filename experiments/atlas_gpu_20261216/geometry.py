"""Exact Euclidean silhouettes and kNN. Only one block of distances is resident."""
import numpy as np
from numba import njit

@njit(cache=True)
def score(sums,counts,own):
    if counts[own]<=1:return 0.
    a=sums[own]/(counts[own]-1)
    b=np.inf
    for j in range(len(counts)):
        if j!=own and counts[j]>0:
            b=min(b,sums[j]/counts[j])
    if not np.isfinite(b) or max(a,b)==0.:return 0.
    return (b-a)/max(a,b)

@njit(cache=True)
def reduce_rows(block,offset,y,b,t,ny,nb,nt,ix,dist,raw):
    k=ix.shape[1]
    acc=np.zeros(len(ny))
    sb=np.zeros(nb.shape[1])
    st=np.zeros(nt.shape[1])
    best=np.empty(k)
    for row in range(len(block)):
        i=offset+row
        acc[:]=0.
        sb[:]=0.
        st[:]=0.
        best[:]=np.inf
        best[0]=0.
        ix[i,0]=i
        typ=y[i]
        for j in range(len(y)):
            if i==j:continue
            d=np.sqrt(max(0.,block[row,j]))
            a=y[j]
            acc[a]+=d
            if a==typ:
                sb[b[j]]+=d
                st[t[j]]+=d
            if d<best[k-1]:
                r=k-1
                while r>1 and d<best[r-1]:
                    best[r]=best[r-1]
                    ix[i,r]=ix[i,r-1]
                    r-=1
                best[r]=d
                ix[i,r]=j
        dist[i,:]=best
        raw[i,0]=score(acc,ny,typ)
        raw[i,1]=score(sb,nb[typ],b[i])
        raw[i,2]=score(st,nt[typ],t[i])

def encode(x):
    return np.unique(x,return_inverse=True)[1].astype(np.int32)

def geometry(x,obs,k=15,report=None):
    n=len(x)
    assert n==len(obs) and n>=k and np.isfinite(x).all()
    a=np.ascontiguousarray(x,dtype=np.float64)
    if a is x:a=a.copy()
    a-=a.mean(axis=0)
    sq=np.einsum('ij,ij->i',a,a)
    y,b,t=(encode(obs[c].to_numpy()) for c in ['celltype','batch','tech'])
    ny=np.bincount(y)
    def table(g):
        out=np.zeros((len(ny),int(g.max())+1),dtype=np.int64)
        np.add.at(out,(y,g),1)
        return out
    nb,nt=table(b),table(t)
    ix=np.full((n,k),-1,np.int32)
    dist=np.zeros((n,k),np.float32)
    raw=np.zeros((n,3),float)
    step=max(32,min(2048,(384*2**20)//(8*n)))
    milestone=1
    for lo in range(0,n,step):
        hi=min(lo+step,n)
        block=a[lo:hi]@a.T
        block*=-2
        block+=sq[None,:]
        block+=sq[lo:hi,None]
        reduce_rows(block,lo,y,b,t,ny,nb,nt,ix,dist,raw)
        del block
        if report and hi>=milestone*n/10:
            report(hi,n)
            milestone+=1
    assert ix.min()>=0 and np.array_equal(ix[:,0],np.arange(n)) and np.isfinite(dist).all()
    assert np.isfinite(raw).all()
    details=[]
    for j,typ in enumerate(np.unique(obs.celltype)):
        for col,key,counts in [(1,'batch',nb[j]),(2,'tech',nt[j])]:
            ng=int(np.count_nonzero(counts))
            if 1<ng<ny[j]:
                details.append(dict(cell_type=str(typ),labels=key,asw=float(1-np.abs(raw[y==j,col]).mean()),n=int(ny[j]),batches=ng))
    def mean(key):
        vals=[z['asw'] for z in details if z['labels']==key]
        return float(np.mean(vals)) if vals else None
    return ix,dist,dict(cell_type_asw=float((raw[:,0].mean()+1)/2),batch_asw=mean('batch'),tech_asw=mean('tech'),by_type=details)
