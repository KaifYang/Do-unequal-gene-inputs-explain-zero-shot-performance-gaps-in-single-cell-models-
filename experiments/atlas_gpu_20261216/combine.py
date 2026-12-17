"""Consolidated summary tables and figures only, without the large caches."""
from pathlib import Path
import pandas as pd, hashlib, json
from zipfile import ZipFile, ZIP_DEFLATED
BASE=Path(__file__).resolve().parent
OUT=BASE/'results'
SOURCES={'Pancreas':BASE.parent/'pancreas_gpu/results', 'PBMC 12k':BASE/'pbmc12/results','PBMC 95k':BASE/'pbmc95/results',
         'Immune':BASE/'immune/results','Tabula Sapiens':BASE/'tabula/results'}
def main():
    OUT.mkdir(exist_ok=True)
    for name,folder in SOURCES.items():
        if name=='Pancreas':continue
        manifest=json.loads((folder/'complete.json').read_text())
        for f,h in [('table1.csv','table_sha'),('scores.csv','scores_sha')]:
            assert hashlib.sha256((folder/f).read_bytes()).hexdigest()==manifest[h]
    sheets=['table1','contrast_summary','extension_summary','sweep','scores']
    with pd.ExcelWriter(OUT/'all_datasets.xlsx',engine='openpyxl') as writer:
        for sheet in sheets:
            datasets=[]
            for name,folder in SOURCES.items():
                frame=pd.read_csv(folder/(sheet+'.csv'))
                if name=='Pancreas' and sheet=='table1':
                    frame['full_eligible_avg_bio']=frame.native
                    frame['eligible_cells']=16382
                    frame['cells_per_cohort']=16382
                    frame['cohorts']=1
                frame.insert(0,'dataset',name)
                frame.insert(1,'evaluation','10 paired 10% draws' if name in ('Immune','Tabula Sapiens') else 'Full eligible cohort')
                datasets.append(frame)
            df=pd.concat(datasets,ignore_index=True)
            df.to_csv(OUT/(sheet+'.csv'),index=False)
            df.to_excel(writer,index=False,sheet_name=sheet,freeze_panes=(1,2))
            ws=writer.sheets[sheet]
            ws.auto_filter.ref=ws.dimensions
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width=min(35,max(15,len(col[0].value)+3, max(len(str(c.value)) for c in col[:10])+1))
    with ZipFile(OUT/'summary.zip','w',ZIP_DEFLATED,compresslevel=4) as archive:
        archive.write(OUT/'all_datasets.xlsx','all_datasets.xlsx')
        for name,folder in SOURCES.items():
            for file in [*folder.glob('figure*.pdf'),*folder.glob('report.md'),*(folder/(s+'.csv') for s in sheets)]:
                archive.write(file,name+'/'+file.name)
        for file in [*BASE.glob('*.py'),*BASE.glob('*.sh'),*BASE.glob('*.md'),BASE/'requirements.lock.txt']:
            archive.write(file,'code/'+file.name)
        for file in BASE.glob('*/design.json'):archive.write(file,'code/'+str(file.relative_to(BASE)))
    with ZipFile(OUT/'summary.zip') as check:assert check.testzip() is None
    (OUT/'complete.json').write_text(json.dumps(dict(datasets=list(SOURCES),tables=sheets),indent=2)+'\n')
if __name__=='__main__':main()
