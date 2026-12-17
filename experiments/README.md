# Full experiment workflow

Use the [CPU replay](../README.md) to check the paper from the bundled scores. This section is for rerunning inference and clustering from the source matrices. The report data are already available in the repository. Work in a fresh clone to keep the saved results separate.

## Environment

The original runs used Linux, multiprocessing with fork, two separate Python environments and an NVIDIA A100 GPU slice with 10 GB of device memory. Large atlases require ample host memory and disk space for token streams, matrices and exact neighbor calculations. The wrapper uses local storage in place of the original SSH transfer queue. It keeps the numerical analysis stages and checksums. The complete local GPU workflow has not been independently rerun.

Use Python 3.12 and Bash with GNU core utilities. Use the CPU environment snapshots in the two pipeline folders as references. The original CPU runtime used Scanpy, Scanpy's Seurat v3 dependency scikit-misc, anndata, igraph, louvain, UMAP, PyNNDescent, h5py, SciPy, scikit-learn, pandas, NumPy, Numba, Matplotlib and openpyxl. The lock files record the full CPU environment, including CPU-only torch and unrelated packages. Use a separate CUDA-enabled environment for GPU inference. The recorded GPU environment used Python 3.12.3, torch 2.14.0+cu132, CUDA 13.2, transformers 5.22.2 and NumPy 2.3.5.

Set CPU_PYTHON and GPU_PYTHON to absolute interpreter paths for your environments. The default is python3 for each stage. Keep Python assertions enabled. All commands below run from the repository root.

## Input files

Place the following matrices under `experiments/datasets/js2/`. Each design.json lists the expected file name, SHA-256 digest, cohort size, random seeds and ranking rules. An equivalent matrix serialized again can have a different checksum. Establish provenance and document any changed input before revising a design file.

| Dataset key | File | Original source or preparation |
|---|---|---|
| pancreas | pancreas_scib.h5ad | [Pancreas archive](https://figshare.com/ndownloader/files/43480497) from the [benchmark repository](https://github.com/microsoft/zero-shot-scfoundation). Preserve celltype, batch and tech. |
| pbmc12 | pbmc_12k.h5ad | scvi-tools 1.5.3 pbmc_dataset(), combining PBMC 8k and 4k. The run used 12,039 cells and 3,346 input genes. |
| pbmc95 | pbmc_95k.h5ad | [Purified PBMC](https://exampledata.scverse.org/scvi-tools/PurifiedPBMCDataset.h5ad) with batch 7 removed, leaving 94,655 cells. |
| immune | immune_global.h5ad | [Cross-tissue Immune Cell Atlas](https://cellgeni.cog.sanger.ac.uk/pan-immune/CountAdded_PIP_global_object_for_cellxgene.h5ad), counts layer. |
| tabula | TabulaSapiens.h5ad | [Tabula Sapiens version 5](https://doi.org/10.6084/m9.figshare.14267219.v5), raw_counts layer. |

For the published scores, save the Additional file 1 Excel workbook from [Kedzierska et al.](https://doi.org/10.1186/s13059-025-03574-x) as `published_supplement.xlsx` in both pipeline directories. The paper calls the scores Table S1 and the workbook labels the sheet TableS6.

Obtain the checkpoints from [scGPT-human](https://huggingface.co/wanglab/scGPT-human/tree/a24c237) and [Geneformer V1](https://huggingface.co/ctheodoris/Geneformer/tree/5d0082c). Follow the original data and model access terms. The scripts verify the files against hashes in encoder.py and gpu.py. Use trusted checkpoint and dictionary files only.

| Directory relative to experiments/ | Contents |
|---|---|
| zero_shot_experiments/data/scgpt/ | args.json, best_model.pt, vocab.json |
| zero_shot_experiments/data/model/ | config.json, model.safetensors, gene_median_dictionary.pkl, gene_name_id_dict.pkl, token_dictionary.pkl |
| weights/scgpt/scGPT_human/ | Same three scGPT files listed above |
| weights/Geneformer/default/ | config.json and pytorch_model.bin for the audited V1 encoder |

The GPU stage uses the weights folder by default. To relocate it, export PANCREAS_WEIGHTS with an absolute path for all five datasets. No automatic downloads occur. The two Geneformer checkpoint formats serve different stages.

## Run one dataset at a time

```bash
for dataset in pancreas pbmc12 pbmc95 immune tabula
do
    bash experiments/run_local.sh "$dataset" check   || exit 1
    bash experiments/run_local.sh "$dataset" prepare || exit 1
    bash experiments/run_local.sh "$dataset" gpu     || exit 1
    bash experiments/run_local.sh "$dataset" score   || exit 1
done
```

The check stage reads configuration and enumerates encoder jobs. Prepare verifies inputs, freezes the eligible population, selects panels, tokenizes and audits coverage. GPU generates embeddings after checkpoint verification. Score uses the saved embeddings to evaluate 20 Louvain resolutions and a fixed setting of 1.0. Per-dataset outputs are written under pancreas_gpu/results and atlas_gpu_20261216/{pbmc12,pbmc95,immune,tabula}/results. Use a clean run directory when changing settings because the scripts reuse cached work.

## Rebuild the report tables and plots after all five runs

These commands replace the corresponding CSV summaries and figures in your working copy. Use a separate clone for comparison with the archived scores.

```bash
python experiments/atlas_gpu_20261216/combine.py
python report/extract.py experiments
python report/draw.py
```

Use the CPU replay environment for these last commands. The extraction script also accepts the original team's results ZIP in place of the experiments directory. It exports aggregate values and excludes individual cell identifiers. The per-dataset plots from the experimental pipeline describe the initial experiment plan. The figures drawn by report/draw.py use the final report's E1–E3 organization.
