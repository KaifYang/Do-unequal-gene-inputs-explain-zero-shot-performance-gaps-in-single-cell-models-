import numpy as np, pandas as pd
from scipy import sparse
from sklearn.metrics import silhouette_samples
from sklearn.metrics.pairwise import euclidean_distances
from geometry import geometry
from common import *
def test_against_reference():
    obs=pd.read_csv(R/'cells.csv',dtype=str,keep_default_na=False)
    rows=np.random.default_rng(567).choice(len(obs),800,replace=False)
    obs=obs.iloc[rows].reset_index(drop=True)
    x=sparse.load_npz(matrix_file('Expression','hvg2000'))[rows].toarray()
    x[1]=x[0]
    obs.loc[0,'celltype']='singleton'
    ix,dist,s=geometry(x,obs)
    d=euclidean_distances(x.astype(float))
    np.testing.assert_allclose(dist,np.sort(d,axis=1)[:,:15],atol=1e-5)
    np.testing.assert_allclose(dist,np.take_along_axis(d,ix,axis=1),atol=1e-5)
    np.testing.assert_allclose(s['cell_type_asw'],(1+silhouette_samples(d,obs.celltype,metric='precomputed').mean())/2,atol=1e-9)
    for key in ('batch','tech'):
        by=[]
        for idx in obs.groupby('celltype').indices.values():
            labels=obs.iloc[idx][key]
            if 1<labels.nunique()<len(idx):
                by.append(1-np.abs(silhouette_samples(d[np.ix_(idx,idx)],labels,metric='precomputed')).mean())
        if by:np.testing.assert_allclose(s[key+'_asw'],np.mean(by),atol=1e-9)
        else:assert s[key+'_asw'] is None
    print('PASS',KEY,'kNN, ASW, within-type batch and technology ASW')
if __name__=='__main__':test_against_reference()
