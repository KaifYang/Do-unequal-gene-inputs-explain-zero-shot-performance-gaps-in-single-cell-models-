"""Tasks shared by the scheduler, validator and progress display."""
from common import *

E0=[('Expression','hvg2000'),*NATIVE]
raw=E0+[(m,p) for p in PANELS for m in ['Expression',*MODELS] if (m,p) not in E0]
if 5000 in SIZES: raw += [(m,'limited5000') for m in MODELS]
assert set(raw)==set(ALL_JOBS) and len(raw)==len(ALL_JOBS)
pca=[(m+'PCA',p) for m,p in raw if p in PRIMARY]
DRAWS=[f'draw{i:02d}' for i in range(1,CFG['draws']+1)] or ['full']
# First pass over all comparisons, then the remaining draws. Reuse a single graph across clustering seeds.
TASKS=[('full',m,p) for m,p in E0] if CFG['draws'] else []
TASKS+=[(d,m,p) for d in DRAWS for m,p in raw]
TASKS+=[(d,m,p) for d in DRAWS for m,p in pca]
assert len(set(TASKS))==len(TASKS)

def tag(task):return '_'.join(task)
def job(task):return task[1].removesuffix('PCA'),task[2]
def metric(task):return C/'metrics'/(tag(task)+'.json')
def graph(task):return C/'metrics'/(tag(task)+'_knn.npz')
def grid(task,seed):return C/'metrics'/(tag(task)+f'_seed{seed}.csv')
def available(task):
    m,p=job(task)
    if m=='Expression':return matrix_file(m,p).is_file()
    return (ROOT/'received'/f'{m}_{p}.json').exists()
