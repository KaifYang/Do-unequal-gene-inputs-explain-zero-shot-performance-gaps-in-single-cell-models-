"""Regenerate all figures and verify the results from the included result tables."""
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import pandas as pd
import os
os.chdir(Path(__file__).resolve().parent)
Path('figures').mkdir(exist_ok=True)
mpl.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','font.size':8.0,'text.color':'#152539','axes.labelcolor':'#152539','xtick.color':'#344255','ytick.color':'#152539','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'xtick.major.size':0,'ytick.major.size':0,'axes.axisbelow':True,'axes.unicode_minus':True})
ds=['Pancreas','PBMC 12k','PBMC 95k','Immune','Tabula Sapiens']
mods=['Expression','scGPT','Geneformer']
names=['Direct expression','scGPT-human','Geneformer V1']
cols=['#385286','#BF521A','#007774']
marks=['o','s','^']
def load(n):return pd.read_csv('data/'+n+'.csv')
def save(f,n):
 f.savefig('figures/'+n+'.pdf',bbox_inches=None);plt.close(f)
con=load('contrast_summary').set_index(['dataset','model','representation','selection'])
pan=load('paired').set_index(['dataset','model','representation','selection']).sort_index()
assert len(con)==40 and len(pan)==200
for k,v in con.iterrows():
 x=pan.loc[k,'D']
 assert len(x)==5 and np.allclose([x.mean(),x.std()],[v.D_mean,v.D_sd])
# Figure 3. Secondary selection effects under four protocols.
cm=LinearSegmentedColormap.from_list('D',['#1F5187','#9DC2E1','#F6F7F7','#F4C197','#A9401B'])
f,ax=plt.subplots(figsize=(5.5,2.58));f.subplots_adjust(left=.345,right=.992,top=.822,bottom=.028)
v=np.array([[con.loc[(d,m,r,o),'D_mean'] for r in ['original','PCA30'] for o in ['optimized','fixed']] for d in ds for m in mods[1:]])
ax.imshow(v,cmap=cm,vmin=-.16,vmax=.16,aspect='auto')
ax.set_xticks([]);ax.set_yticks([])
for j in range(4):
 ax.text(j,-.99,['NMI-selected','Fixed 1.0'][j%2],ha='center',va='center',fontsize=7.4)
for j,l in [(.5,'Original dimensions'),(2.5,'30 PCs')]:
 ax.text(j,-1.89,l,ha='center',va='center',weight='bold',fontsize=8)
for i in range(10):
 ax.text(-.60,i,mods[1+i%2],ha='right',va='center',fontsize=7.4)
 if i%2==0:ax.text(-2.57,i+.5,ds[i//2],ha='left',va='center',weight='bold',fontsize=7.3)
 for j in range(4):
  val=v[i,j]; ax.text(j,i,f'{val:+.3f}'.replace('-','−'),va='center',ha='center',color='white' if abs(val)>.098 else '#121B24',fontsize=7.8)
for k in range(1,10):ax.axhline(k-.5,lw=1.9 if not k%2 else .4,color='white')
for k in [1,2,3]:ax.axvline(k-.5,lw=2 if k==2 else .6,color='white')
ax.text(-2.57,-1.81,'−  Model gains more',fontsize=7.35,color='#1F5187',fontweight='bold',va='center')
ax.text(-2.57,-.96,'+  Expression gains more',fontsize=7.35,color='#A9401B',fontweight='bold',va='center')
save(f,'protocols')
ex=load('extension_summary').set_index(['dataset','method','selection'])
adds=load('additions')
for (d,m,o),row in ex.iterrows():
 sub=adds[(adds.dataset==d)&(adds.method==m)&(adds.selection==o)]
 gain=sub.second_hvg-sub.random_extended
 assert len(gain)==5 and np.allclose([gain.mean(),gain.std()],[row.identity_effect,row.identity_sd])
 assert np.allclose(sub.identity_effect,gain)
# In E3, gap changes must be paired within the same random addition set.
g=adds.pivot(index=['dataset','selection','draw'],columns='method',values='identity_effect')
g['gap_scGPT']=g.Expression-g.scGPT
g['gap_Geneformer']=g.Expression-g.Geneformer
stats=g.groupby(level=['dataset','selection']).agg(['mean','std'])
stats.columns=['_'.join(c) for c in stats.columns]
stats.to_csv('data/e3_summary.csv')
assert np.allclose(stats.loc[('Pancreas','optimized'),['gap_scGPT_mean','gap_Geneformer_mean']],[.067,.067],atol=.0005)
assert np.allclose(stats.loc[('Pancreas','fixed'),['gap_scGPT_mean','gap_Geneformer_mean']],[-.014,-.027],atol=.0005)

# Pair the same draws or clustering seeds before summarizing score changes.
runs=load('e1_repeats')
refs=load('scores').query("representation=='original'").set_index(['dataset','method','panel','selection'])
assert np.allclose(runs.avg_bio,(runs.nmi+runs.ari+runs.cell_type_asw)/3)
runs['unit']=runs.cohort.where(runs.cohort!='full',runs.cluster_seed.astype(str))
avg=runs.groupby(['dataset','selection','unit','method','panel'])[['avg_bio','cell_type_asw','ari','nmi']].mean().unstack(['method','panel'])
h='hvg2000';c='common2000';rules=['optimized','fixed'];models=mods[1:]
rows=[]
for d in ds:
 for rule in rules:
  sub=avg.loc[(d,rule)]
  b=sub.avg_bio
  assert len(b)==(5 if d in ds[:3] else 10) and b.notna().all().all()
  for m,p in b.columns:
   assert np.isclose(b[m,p].mean(),refs.loc[(d,m,p,rule),'avg_bio'])
  for m,n in zip(models,['nativeGPT','nativeGF']):
   rec={'dataset':d,'model':m,'rule':rule,'n':len(b)}
   for key,series in {'expr':b['Expression',h],'expr_matched':b['Expression',c],'native':b[m,n],'shared':b[m,h],'matched':b[m,c],
       'delta_shared':b[m,h]-b[m,n],'delta_matched':b[m,c]-b[m,n],
       'gap_native':b['Expression',h]-b[m,n],'gap_shared':b['Expression',h]-b[m,h],'gap_matched':b['Expression',c]-b[m,c],
       'relative_gain':(b[m,c]-b[m,n])-(b['Expression',c]-b['Expression',h]),
       'silhouette_gap':sub.cell_type_asw['Expression',h]-sub.cell_type_asw[m,n],
       'silhouette_delta':sub.cell_type_asw[m,c]-sub.cell_type_asw[m,n]}.items():
    rec[key]=series.mean(); rec[key+'_sd']=series.std()
   rec['n_improved']=int((b[m,c]>b[m,n]).sum())
   rec['n_expression_ahead']=int((b['Expression',c]>b[m,c]).sum())
   rows.append(rec)
r=pd.DataFrame(rows)
r.to_csv('data/paired_summary.csv',index=False)
a=r[r.rule=='optimized'].reset_index(drop=True); b=r[r.rule=='fixed'].reset_index(drop=True)
gf=a[a.model=='Geneformer']
assert (gf.delta_matched>0).sum()==4 and (gf.relative_gain>0).sum()==3 and (gf.silhouette_delta>0).all()
assert ((gf.n_improved==gf.n).sum()==4)
assert (np.sign(a.delta_matched)==np.sign(b.delta_matched)).all()
assert ((np.sign(a.gap_native)==np.sign(b.gap_native))&(np.sign(a.gap_native)==np.sign(a.silhouette_gap))).sum()==8
# Check the matched-panel ranking across paired repeats reported in Table 1.
leaders=avg.avg_bio.xs('optimized',level='selection').xs(c,level='panel',axis=1).idxmax(axis=1)
expected=[{'Expression':5},{'scGPT':5},{'Expression':3,'scGPT':2},{'scGPT':10},{'Expression':10}]
for d,counts in zip(ds,expected):
 assert leaders.loc[d].value_counts().to_dict()==counts
for z in (a,b):
 expected_gains={'Pancreas','PBMC 12k','Immune'}
 if z.rule.iloc[0]=='fixed': expected_gains.add('PBMC 95k')
 assert set(z.query("model=='Geneformer' and relative_gain>0").dataset)==expected_gains
 assert z.groupby('dataset').gap_matched.min().gt(0).sum()==3
 assert np.allclose(z.relative_gain,z.gap_native-z.gap_matched)
t=load('e1_inputs').query("panel=='common2000'")
assert t.recognized.eq(2000).all() and t.groupby('dataset').retained_p50.nunique().eq(1).all()
assert t.groupby('dataset').retained_p50.first().loc[ds].tolist()==[204,203,58,101,84]
rep=load('table1').set_index(['dataset','method']); pub=load('published').set_index(['dataset','method']).loc[rep.index]
assert (rep.full_eligible_avg_bio-pub.avg_bio).abs().le(.07).sum()==14
assert (rep.full_cell_type_asw.fillna(rep.A_cell_type_asw)-pub.silhouette).abs().max()<.05
print(a[['dataset','model','delta_matched','delta_matched_sd','gap_native','gap_matched','gap_matched_sd','relative_gain','silhouette_delta','n_expression_ahead']].round(5).to_string(index=False))
print(runs.query("dataset=='Pancreas' and panel=='hvg2000' and method=='Expression'").groupby('selection')[['resolution','n_clusters']].agg(['min','max']))
# Figure 1. A shared scale for each input intervention and both models.
teal='#006F70'; rust='#B64818'; ink='#152539'
f=plt.figure(figsize=(5.50,3.10))
for j,(key,title) in enumerate([('delta_shared','Shared HVGs'),('delta_matched','Vocabulary-matched HVGs')]):
 ax=f.add_axes([.211+j*.405,.145,.374,.694])
 ax.set_title(title,fontsize=8.5,weight='bold',pad=5)
 ax.set_ylim(10.0,-.63);ax.set_xlim(-.149,.229)
 pos=[0,1,2,3,4,5.5,6.5,7.5,8.5,9.5]
 ax.set_yticks(pos,ds*2 if not j else ['']*10,fontsize=7.45);ax.tick_params(axis='both',pad=2.8)
 ax.set_xticks([-.10,0,.10,.20],['−0.10','0','+0.10','+0.20'],fontsize=7.1)
 for i in [1,3,6.5,8.5]:ax.axhspan(i-.5,i+.5,color='#F0F5F6',zorder=-3)
 ax.axvline(0,lw=.9,color='#4F6172');ax.grid(axis='x',color='#CAD6DC',lw=.5)
 ax.axhline(4.75,lw=.8,color='#B7C7CF')
 for k,z in enumerate([a,b]):
  w=z.set_index(['model','dataset']).loc[[(m,d) for m in models for d in ds]]
  ax.errorbar(w[key],np.array(pos)+(k-.5)*.36,xerr=w[key+'_sd'],fmt=['o','s'][k],color=[teal,rust][k],mfc=[teal,'white'][k],mew=.8,capsize=1.5,lw=1,ms=3.6)
for y,label in [(.668,'scGPT'),(.31,'Geneformer')]:
 f.text(.019,y,label,ha='center',va='center',fontsize=8.2,weight='bold',rotation=90)
f.legend(handles=[Line2D([],[],color=color,marker=mk,mfc=fc,ms=4,lw=1.1,label=lab) for color,mk,fc,lab in [(teal,'o',teal,'NMI-selected resolution'),(rust,'s','white','Fixed resolution (1.0)')]],loc='upper center',bbox_to_anchor=(.55,1.016),ncol=2,frameon=False,fontsize=7.8)
f.text(.57,.012,'Change in model AvgBIO from native input',ha='center',fontsize=8)
save(f,'inputs')

# Figure 2. Use a common color scale. Compare signs across metric types.
f=plt.figure(figsize=(5.5,1.88))
for j,m in enumerate(models):
 ax=f.add_axes([.21+.405*j,.175,.383,.606])
 aa=a[a.model==m];bb=b[b.model==m]
 vals=np.column_stack([aa.gap_native,bb.gap_native,aa.silhouette_gap])
 ax.imshow(vals/.46,cmap=cm,aspect='auto',vmin=-1,vmax=1)
 ax.set_yticks(range(5),ds if not j else ['']*5,fontsize=7.8)
 ax.set_xticks([0,1,2],['Selected','Fixed 1.0','Silhouette'],fontsize=7.25)
 ax.xaxis.tick_top();ax.tick_params(pad=2.4)
 for i in range(5):
  for k,v in enumerate(vals[i]):
   ax.text(k,i,f'{v:+.3f}'.replace('-','−'),ha='center',va='center',fontsize=8.1,color='white' if abs(v)>.29 else '#102639',weight='bold' if i==2 else 'normal')
 for y in [.5,1.5,2.5,3.5]:ax.axhline(y,lw=1,color='white')
 ax.axvline(.5,lw=1,color='white');ax.axvline(1.5,lw=2.2,color='white')
 f.text(.400+.405*j,.941,'Expression minus '+m,ha='center',weight='bold',fontsize=8.4)
f.text(.21,.048,'−  Model leads',color='#1F5187',weight='bold',fontsize=7.9)
f.text(.99,.048,'+  Direct expression leads',ha='right',color='#A9401B',weight='bold',fontsize=7.9)
save(f,'scoring')
print('Verified 20 paired model comparisons, 30 addition contrasts, 40 secondary contrasts and 15 reproductions.')
