"""Verify the complete paired design, then report model and panel contrasts."""
import pandas as pd
from openpyxl import load_workbook
from plan import *
from audit import save

METHODS=['Expression',*MODELS]
NATIVE_PANEL=dict(E0)
METRICS=['avg_bio','nmi','ari','cell_type_asw','batch_asw','tech_asw']
PAPER_ROW={'pbmc12':23,'pbmc95':24,'immune':25,'tabula':26}
NAME={'pbmc12':'PBMC 12k','pbmc95':'PBMC 95k','immune':'Immune','tabula':'Tabula Sapiens'}

def verify():
    assert sha(R/'token_audit.csv')==json.loads((R/'audited.json').read_text())['sha']
    run=json.loads((R/'gpu_run.json').read_text())
    for f,h in run['code_sha'].items():assert sha(BASE/f)==h
    ids=np.load(C/'cell_ids.npy')
    assert run['cells_sha']==digest(ids) and run['design']==sha(ROOT/'design.json')
    files={path:h for h,path in [line.split('  ') for line in (R/'gpu.sha256').read_text().splitlines()]}
    assert len(files)==len(GPU_JOBS)
    hashes={}
    info=[]
    for m,p in ALL_JOBS:
        path=matrix_file(m,p)
        hashes[m,p]=h=sha(path)
        if m=='Expression':continue
        proof=json.loads((ROOT/'received'/f'{m}_{p}.json').read_text())
        assert h==proof['sha']==files[str(path.relative_to(ROOT))]
        assert proof['input_sha']==json.loads((ROOT/'ready'/f'{m}_{p}.json').read_text())['sha']
        assert proof['run_sha']==sha(R/'gpu_run.json') and proof['cells']==N
        info.append(dict(method=m,panel=p,**{k:v for k,v in proof.items() if k!='job'}))
    save('inference',info)
    assert len(list(R.glob('pilot_*.json')))==6
    return hashes

def collect(hashes):
    ids=np.load(C/'cell_ids.npy')
    cell_hash={'full':digest(ids)}
    for d in DRAWS:
        if d!='full':cell_hash[d]=digest(ids[np.load(R/'cohorts'/(d+'.npy'))])
    grids,selected,types,timing=[],[],[],[]
    for task in TASKS:
        d,method,p=task
        m,_=job(task)
        rep='original' if m==method else 'PCA30'
        meta=json.loads(metric(task).read_text())
        assert tuple(meta['task'])==task and meta['genes_sha']==panel_hash(p)
        assert meta['matrix_sha']==hashes[m,p] and meta['cell_sha']==cell_hash[d] and graph(task).exists()
        assert meta['n']==(N if d=='full' else round(.1*N))
        ident=dict(cohort=d,method=m,panel=p,representation=rep)
        for row in meta['by_type']:types.append(dict(**ident,**row))
        base=dict(**ident,cells=meta['n'],dim=meta['dim'],genes=meta['genes'],**{k:meta[k] for k in METRICS[3:]})
        seconds=0.
        for seed in SEEDS:
            q=pd.read_csv(grid(task,seed))
            assert len(q)==20 and (q.cluster_seed==seed).all() and (q.matrix_sha==hashes[m,p]).all()
            assert (q.method==method).all() and (q.panel==p).all() and (q.cohort==d).all()
            np.testing.assert_allclose(q.resolution,np.arange(1,21)/10)
            assert np.isfinite(q[['avg_bio','nmi','ari']].values).all()
            np.testing.assert_allclose(q.avg_bio,(q.nmi+q.ari+base['cell_type_asw'])/3,atol=1e-12)
            q['method']=m
            q['representation']=rep
            q['cell_type_asw']=base['cell_type_asw']
            grids.append(q)
            seconds+=q.seconds.iloc[0]
            for mode,i in [('optimized',q.nmi.idxmax()),('fixed',q.index[q.resolution==CFG['fixed_resolution']][0])]:
                row=q.loc[i]
                selected.append(dict(**base,selection=mode,cluster_seed=seed,resolution=row.resolution,
                                     n_clusters=int(row.n_clusters),avg_bio=row.avg_bio,nmi=row.nmi,ari=row.ari))
        timing.append(dict(**ident,geometry_seconds=meta['seconds'],cluster_worker_seconds=seconds,variance=meta['variance'],
                           genes_sha=meta['genes_sha'],matrix_sha=meta['matrix_sha'],cell_sha=meta['cell_sha']))
    save('resolution_grid',pd.concat(grids,ignore_index=True))
    save('batch_by_type',pd.DataFrame(types,columns=['cohort','method','panel','representation','cell_type','labels','asw','n','batches']))
    save('runtimes',timing)
    rows=save('scores_by_seed',selected)
    for k in METRICS:rows[k]=pd.to_numeric(rows[k],errors='raise')
    identity=['method','panel','representation','selection','genes','dim','cells']
    groups=rows.groupby(['cohort',*identity],sort=False)
    per=groups[METRICS].mean()
    per['cluster_sd']=groups.avg_bio.std()
    assert (groups.size()==len(SEEDS)).all() and len(per)==2*len(TASKS)
    per=save('scores_by_cohort',per.reset_index())
    draws=per.loc[per.cohort.isin(DRAWS)]
    groups=draws.groupby(identity,sort=False)
    scores=groups[METRICS].mean()
    scores['cohort_sd']=groups.avg_bio.std()
    scores['cohorts']=groups.size()
    scores['mean_cluster_sd']=groups.cluster_sd.mean()
    assert (scores.cohorts==len(DRAWS)).all() and len(scores)==2*(len(raw)+len(pca))
    return per,save('scores',scores.reset_index())

def paired_draws(per):
    rows=[]
    for (d,rep,mode),g in per.loc[per.cohort.isin(DRAWS)].groupby(['cohort','representation','selection']):
        s=g.set_index(['method','panel']).avg_bio
        for model in MODELS:
            for seed in SEEDS:
                expr=s['Expression','hvg1000']-s['Expression',f'random{seed}']
                gain=s[model,'hvg1000']-s[model,f'random{seed}']
                rows.append(dict(cohort=d,representation=rep,selection=mode,model=model,draw=seed,expression_gain=expr,model_gain=gain,D=expr-gain))
    save('paired_by_cohort',rows)
def contrasts(scores):
    result = []
    for (rep, mode), group in scores.groupby(["representation", "selection"]):
        score = group.set_index(["method", "panel"]).avg_bio
        for model in MODELS:
            e = score["Expression", "hvg1000"]
            f = score[model, "hvg1000"]
            for seed in SEEDS:
                ec = score["Expression", f"random{seed}"]
                fc = score[model, f"random{seed}"]
                d = (e - f) - (ec - fc)
                np.testing.assert_allclose(d, (e - ec) - (f - fc), atol=1e-12)
                result.append(
                    dict(
                        representation=rep,
                        selection=mode,
                        model=model,
                        draw=seed,
                        expression_hvg=e,
                        expression_random=ec,
                        model_hvg=f,
                        model_random=fc,
                        expression_gain=e - ec,
                        model_gain=f - fc,
                        gap_hvg=e - f,
                        gap_random=ec - fc,
                        D=d,
                    )
                )
    d = save("paired_contrasts", result)
    save(
        "contrast_summary",
        d.groupby(["representation", "selection", "model"])
        .agg(
            draws=("D", "size"),
            D_mean=("D", "mean"),
            D_sd=("D", "std"),
            D_min=("D", "min"),
            D_max=("D", "max"),
            positive_draws=("D", lambda x: int((x > 0).sum())),
            expression_gain=("expression_gain", "mean"),
            expression_sd=("expression_gain", "std"),
            model_gain=("model_gain", "mean"),
            model_sd=("model_gain", "std"),
        )
        .reset_index(),
    )
    added = []
    for mode, g in scores[scores.representation == "original"].groupby("selection"):
        score = g.set_index(["method", "panel"]).avg_bio
        for method in METHODS:
            core, hvg = score[method, "hvg1000"], score[method, "hvg2000"]
            for seed in SEEDS:
                rand = score[method, f"added{seed}"]
                added.append(
                    dict(
                        selection=mode,
                        method=method,
                        draw=seed,
                        core=core,
                        second_hvg=hvg,
                        random_extended=rand,
                        hvg_gain=hvg - core,
                        random_gain=rand - core,
                        identity_effect=hvg - rand,
                    )
                )
    a = save("extensions", added)
    save(
        "extension_summary",
        a.groupby(["selection", "method"])
        .agg(
            core=("core", "mean"),
            hvg2000=("second_hvg", "mean"),
            random2000=("random_extended", "mean"),
            hvg_gain=("hvg_gain", "mean"),
            random_gain=("random_gain", "mean"),
            random_gain_sd=("random_gain", "std"),
            identity_effect=("identity_effect", "mean"),
            identity_sd=("identity_effect", "std"),
        )
        .reset_index(),
    )


def comparisons(per,scores):
    paper=load_workbook(BASE/'published_supplement.xlsx',data_only=True)['TableS6']
    row=PAPER_ROW[KEY]
    native=per.query("cohort=='full' and representation=='original' and selection=='optimized'").set_index(['method','panel'])
    q=scores.query("representation=='original' and selection=='optimized'")
    s=q.set_index(['method','panel'])
    base=s.loc[('Expression','hvg2000'),'avg_bio']
    table=[]
    for m,col,adj in zip(METHODS,['C','O','Q'],['D','P','R']):
        a=s.loc[(m,NATIVE_PANEL[m])]
        b=s.loc[(m,'hvg2000')]
        full=native.loc[(m,NATIVE_PANEL[m])]
        pub=paper[f'{col}{row}'].value
        values=dict(method=m,published=pub,source_cell=f'TableS6!{col}{row}',published_subsamples=paper[f'{adj}{row}'].value,
                    full_eligible_avg_bio=full.avg_bio,eligible_cells=N,delta_published=full.avg_bio-pub,
                    cohorts=len(DRAWS),cells_per_cohort=int(a.cells),native=a.avg_bio,universal=b.avg_bio,
                    gap_A=base-a.avg_bio,gap_B=base-b.avg_bio,gap_A_minus_B=b.avg_bio-a.avg_bio,
                    reversal=(base-a.avg_bio)*(base-b.avg_bio)<0)
        for k in ['nmi','ari','cell_type_asw','batch_asw']:
            values['full_'+k]=full[k]
            values['A_'+k]=a[k]
            values['B_'+k]=b[k]
        table.append(values)
    save('table1',table)
    audit=pd.read_csv(R/'token_audit.csv')
    a=q.merge(audit.query("tech=='all'").rename(columns={'cells':'token_audit_cells'}),on=['method','panel'],validate='one_to_one')
    assert len(a)==len(ALL_JOBS)
    save('sweep',a[a.panel.isin([f'hvg{k}' for k in SIZES])].sort_values(['genes','method']))
    save('vocabulary_check',a[a.panel.isin(['hvg2000','common2000'])])
    if 5000 in SIZES:
        lim=a[a.method.isin(MODELS) & a.panel.isin(['limited5000','hvg5000'])].copy()
        lim['delta_from_default']=[z.avg_bio-s.loc[(z.method,'hvg5000'),'avg_bio'] for z in lim.itertuples()]
        save('budget_check',lim)
    return pd.DataFrame(table)

def report(table):
    prep=json.loads((R/'prepared.json').read_text())
    contrasts=pd.read_csv(R/'contrast_summary.csv').query("selection=='optimized' and representation=='original'")
    scope=f"ten paired 10% draws of {round(.1*N):,} cells each" if CFG['draws'] else f"all {N:,} eligible cells"
    lines=[f"# {NAME[KEY]} gene selection experiment",'',
           f"{N:,} of {prep['source_cells']:,} cells passed the common eligibility rule. The comparison uses {scope}. "
           "The native reference also uses all eligible cells. The top-2,000 direct expression baseline stays fixed across the A and B comparisons.",'',
           '## AvgBIO','','| Method | Published | All eligible, native | A on paired cells | B on paired cells | Gap A − gap B |','|---|---:|---:|---:|---:|---:|']
    for z in table.itertuples():
        lines.append(f'| {z.method} | {z.published:.3f} | {z.full_eligible_avg_bio:.3f} | {z.native:.3f} | {z.universal:.3f} | {z.gap_A_minus_B:+.3f} |')
    lines+=['','## Matched 1,000-gene panels','',
            'D is the direct-expression gain from using HVGs minus the corresponding gain for the frozen model. Values below average clustering seeds and cell draws first. The SD describes the five matched panels.','']
    for z in contrasts.itertuples():
        lines.append(f'- {z.model} yielded mean D {z.D_mean:+.4f} with SD {z.D_sd:.4f}. D was positive on {z.positive_draws} of 5 panels.')
    lines+=['','![Paired contrasts](figure1_paired.png)','', '![Token and score sweep](figure2_sweep.png)','',
            '![Gene extensions](figure3_extensions.png)','',
            '## Interpretation and provenance','',
            'The [published comparison](https://doi.org/10.1186/s13059-025-03574-x) is transcribed from TableS6 in the supplied workbook. '
            'The analysis uses a shared cohort across all tested panels, exact Euclidean neighbors and silhouettes, Louvain over 20 resolutions and five seeds. '
            'The fixed-resolution and PCA results are in scores.csv. Per-cohort and seed results are stored separately. '
            'Token summaries cover the entire eligible cohort. See exclusions.csv for the reason each omitted cell failed eligibility.']
    if KEY=='pbmc12':lines+=['','Only 3,345 genes passed QC, so the sweep ends at 3,000.']
    if KEY=='pbmc95':lines+=['','Batch metrics are undefined because the benchmark has one batch.']
    if CFG['draws']:lines+=['','The source X matrix is transformed. The native scGPT selection follows the released X-based path. Controlled panels use the count layer. Both atlases were included in scGPT pretraining.']
    atomic(R/'report.md',lambda p:p.write_text('\n'.join(lines)+'\n'))

def main():
    from plots import paired,sweep,extension
    per,scores=collect(verify())
    paired_draws(per)
    contrasts(scores)
    table=comparisons(per,scores)
    paired()
    sweep()
    extension()
    report(table)
    dump(R/'complete.json',dict(dataset=KEY,cells=N,passes=len(GPU_JOBS),graphs=len(TASKS),seed_grids=len(TASKS)*len(SEEDS),
                                table_sha=sha(R/'table1.csv'),scores_sha=sha(R/'scores.csv')))
    log('Verified and reported',KEY)
if __name__=='__main__':main()
