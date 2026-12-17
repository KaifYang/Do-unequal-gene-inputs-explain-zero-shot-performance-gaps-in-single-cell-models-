# Do unequal gene inputs explain zero-shot performance gaps in single-cell models?

CSCI 567 • University of Southern California

We compared direct expression, frozen scGPT-human and frozen Geneformer V1 on Pancreas, PBMC 12k, PBMC 95k, Immune and Tabula Sapiens. We examined cell-type separation in the benchmark by [Kedzierska et al. (2025)](https://doi.org/10.1186/s13059-025-03574-x).

With NMI-selected clustering, vocabulary matching improved Geneformer's AvgBIO on four datasets. Geneformer gained more than direct expression on three. The distinction matters because vocabulary matching also changes the expression baseline.

## Recreate the report figures from saved scores

Run from the repository root using Python 3.11 or 3.12. This path works on CPU with the included tables.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python report/draw.py
```

On Windows PowerShell use `.venv\Scripts\Activate.ps1` for activation. Leave Python assertions enabled. The script checks the paired comparisons against the saved results and writes three PDF figures in `report/figures/`. It also regenerates two numerical summaries in `report/data/`.

| Report item | Files under report/ | Comparison |
|---|---|---|
| E1, Figure 1, Tables 1 and 5 | [paired_summary.csv](report/data/paired_summary.csv), figures/inputs.pdf | Native, shared and vocabulary-matched inputs |
| E2, Figure 2 | [e1_repeats.csv](report/data/e1_repeats.csv), figures/scoring.pdf | Same native embeddings scored with NMI-selected resolution, fixed 1.0 and silhouette |
| E3, Table 7 | [e3_summary.csv](report/data/e3_summary.csv), [additions.csv](report/data/additions.csv) | Add ranks 1,001–2,000 or five expression- and detection-matched alternatives to a fixed 1,000-gene core |
| Appendix A | [published.csv](report/data/published.csv), [table1.csv](report/data/table1.csv) | Published scores and full-cohort reruns |
| Appendix C | [e1_inputs.csv](report/data/e1_inputs.csv), [shared_vs_matched.csv](report/data/shared_vs_matched.csv) | Coverage and median retained counts |
| Appendix D, Figure 3 | [paired.csv](report/data/paired.csv), figures/protocols.pdf | Top 1,000 HVGs against matched sets under both resolution rules and the PCA check |

### How to read the scores

- AvgBIO averages NMI, ARI and rescaled cell-type silhouette. A positive gap means expression leads. Relative gain equals the native gap minus the vocabulary-matched gap. A positive relative gain favors the model.
- Native uses `nativeGPT` and `nativeGF`. Shared uses `hvg2000`. Vocabulary matching uses `common2000`. The expression baseline changes from `hvg2000` to `common2000` for the matched comparison. The label `optimized` means NMI-selected resolution.
- E1 pairs five clustering seeds for Pancreas and both PBMC studies. Atlas comparisons pair ten stratified 10% draws after averaging seeds within each draw. E3 uses five alternative gene sets. All differences use unrounded scores.
- The original pipeline called the whole-panel 1,000-gene contrast its primary comparison. It appears in Appendix D. The final report emphasizes vocabulary matching after checking coverage. The file named `table1.csv` retains its original pipeline name and contains reproduction results.

## Run the models from source data

[Full experiment instructions](experiments/README.md) cover inputs, checkpoint versions, preprocessing, frozen inference, scoring and aggregation. The original CPU and GPU jobs ran separately. A local launcher now connects those stages using shared storage. Raw cell matrices, per-cell metadata, model weights and machine-specific transfer scripts are excluded.

## Contributors

Clive Yang ran the PBMC studies, Romario Gualdron-Hurtado ran Immune, Adarsh Srinivasan ran Tabula Sapiens and Jaivardhan Tamminana ran Pancreas. All authors contributed to the study design and report.
