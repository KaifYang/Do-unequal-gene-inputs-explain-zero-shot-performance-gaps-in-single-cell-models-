"""Extract aggregate report inputs from the experiment tree or the original team archive."""
from pathlib import Path
import sys,os
import zipfile,pandas as pd,numpy as np
class RunDirectory:
 def __init__(self, root): self.root = root
 def path(self, key): return self.root / key.split('/',1)[1]
 def read(self, key): return self.path(key).read_bytes()
 def open(self, key): return self.path(key).open('rb')
 def close(self): pass

if len(sys.argv) != 2:
 raise SystemExit("Usage: python report/extract.py experiments  (or supply the original results ZIP)")
src=Path(sys.argv[1]).resolve()
z=RunDirectory(src) if src.is_dir() else zipfile.ZipFile(src)
os.chdir(Path(__file__).resolve().parent)
Path('data').mkdir(exist_ok=True)
for table in ['scores','table1','contrast_summary','extension_summary']:
 Path('data/'+table+'.csv').write_bytes(z.read('CSCI567_scripts_and_results/atlas_gpu_20261216/results/'+table+'.csv'))
overlap=[];paired=[];extensions=[];members=[]
ds=['Pancreas','PBMC 12k','PBMC 95k','Immune','Tabula Sapiens']
raw=[]; cov=[]
for d,k in zip(ds,['pancreas_gpu']+['atlas_gpu_20261216/'+s for s in ['pbmc12','pbmc95','immune','tabula']]):
 def load(n):return pd.read_csv(z.open('CSCI567_scripts_and_results/'+k+'/results/'+n+'.csv'))
 x=load('extensions');x['dataset']=d;extensions.append(x)
 p=load('paired_contrasts'); p['dataset']=d
 paired.append(p[['dataset','representation','selection','model','draw','expression_hvg','expression_random','model_hvg','model_random','expression_gain','model_gain','gap_hvg','gap_random','D']])
 v=load('panel_overlap')
 v=v[(v['first']=='nativeGPT')&(v['second']=='hvg2000')].copy()
 v['dataset']=d
 overlap.append(v)
 a=load('scores_by_seed')
 if 'cohort' not in a:a['cohort']='full'
 panels=['hvg2000','common2000','nativeGPT','nativeGF']
 a=a[(a.panel.isin(panels))&(a.representation=='original')&((a.cohort=='full')==(d in ds[:3]))].copy()
 a['dataset']=d
 raw.append(a[['dataset','cohort','method','panel','selection','cluster_seed','avg_bio','cell_type_asw','nmi','ari','n_clusters','resolution']])
 c=load('token_audit')
 c=c[(c.tech=='all')&(c.panel.isin(panels)|c.panel.str.startswith('added'))].copy()
 c['dataset']=d
 cov.append(c[['dataset','method','panel','candidates','recognized','retained_p50','clipped_cells','cells','clipped_fraction']])
 def genes(tag):
  return set(z.read('CSCI567_scripts_and_results/'+k+'/results/panels/'+tag+'.txt').decode().splitlines())
 h=genes('hvg2000');m=genes('common2000')
 assert len(h)==len(m)==2000
 members.append((d,len(h&m),len(h-m)))
pd.DataFrame(members,columns=['dataset','overlap','replaced']).to_csv('data/shared_vs_matched.csv',index=False)
a=pd.concat(raw);c=pd.concat(cov)
print('Collected aggregate input statistics for',len(ds),'datasets.')
a.to_csv('data/e1_repeats.csv',index=False);c.to_csv('data/e1_inputs.csv',index=False)

pd.concat(overlap).to_csv('data/overlap.csv',index=False)
pd.concat(paired).to_csv('data/paired.csv',index=False)
pd.concat(extensions).to_csv('data/additions.csv',index=False)
import io
from openpyxl import load_workbook
sheet=load_workbook(io.BytesIO(z.read('CSCI567_scripts_and_results/atlas_gpu_20261216/published_supplement.xlsx')),data_only=True,read_only=True)['TableS6']
rows=list(sheet.values)
records=[]
for d,i in zip(ds,[3,5,6,7,8]):
 for model,j in zip(['Expression','Harmony','scVI','scGPT','Geneformer'],[3,5,7,15,17]):
  records.append([d,model]+[rows[i+offset-1][j-1] for offset in [0,6,12,18]])
pd.DataFrame(records,columns=['dataset','method','silhouette','nmi','ari','avg_bio']).to_csv('data/published.csv',index=False)
z.close()
