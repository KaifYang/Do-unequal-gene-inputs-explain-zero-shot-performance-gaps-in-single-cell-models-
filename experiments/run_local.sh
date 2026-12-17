#!/usr/bin/env bash
# Run the existing pipeline stages with shared local storage instead of remote transfers.
set -euo pipefail
cd "$(dirname "$0")"
base="$PWD"
key="${1:-}"
stage="${2:-}"
case "$key" in
    pancreas) code="$base/pancreas_gpu"; work="$code" ;;
    pbmc12|pbmc95|immune|tabula)
        code="$base/atlas_gpu_20261216"; work="$code/$key"
        export RUN_DATASET="$key" ;;
    *) echo 'Usage: bash experiments/run_local.sh {pancreas|pbmc12|pbmc95|immune|tabula} {prepare|gpu|score|check}' >&2;exit 2 ;;
esac
cd "$code"
export OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 MPLBACKEND=Agg
export PANCREAS_WEIGHTS="${PANCREAS_WEIGHTS:-$base/weights}"
cpu="${CPU_PYTHON:-python3}"
gpu="${GPU_PYTHON:-python3}"
umask 077
case "$stage" in
    check)
        "$cpu" -c 'import common as c; print(c.CFG["dataset"], c.CFG["file"], len(c.GPU_JOBS), "inference jobs")'
        ;;
    prepare)
        mkdir -p "$work"/{cache/{inputs,embeddings,metrics},results/{panels,cohorts},logs,ready,checks,received}
        "$cpu" prepare.py
        "$cpu" tokens.py
        "$cpu" audit.py
        if [[ "$key" == pancreas ]]; then
            sha256sum cache/inputs/*.npz cache/cell_ids.npy results/panels/*.txt design.json > inputs.sha256
        fi
        ;;
    gpu)
        if [[ "$key" == pancreas ]]; then
            sha256sum -c --quiet inputs.sha256
            "$gpu" gpu.py --pilot
            "$gpu" gpu.py
        else
            test -s "$work/results/audited.json"
            "$gpu" gpu.py
            "$cpu" collect_local.py
        fi
        ;;
    score)
        (cd "$work" && sha256sum -c --quiet results/gpu.sha256)
        test -f published_supplement.xlsx || { echo 'See experiments/README.md for the reference workbook.' >&2;exit 1; }
        if [[ "$key" == pancreas ]]; then
            "$cpu" evaluate.py --workers "${SCORE_WORKERS:-18}" --geometry "${GEOMETRY_WORKERS:-5}"
            "$cpu" check_reference.py
            "$cpu" summarize.py
            "$cpu" plots.py
        else
            "$cpu" score.py
            "$cpu" summarize.py
        fi
        ;;
    *) echo 'Expected check, prepare, gpu or score.' >&2;exit 2 ;;
esac
