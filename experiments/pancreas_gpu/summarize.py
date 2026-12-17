"""Assemble paired scores and contrasts only after validating the full seed-by-panel grid."""

import json
from itertools import combinations
import numpy as np
import pandas as pd
from openpyxl import load_workbook

from common import (
    R,
    C,
    ROOT,
    CFG,
    SEEDS,
    N,
    SIZES,
    MODELS,
    NATIVE as NATIVE_MODELS,
    GPU_JOBS,
    digest,
    gene_list,
    load_matrix,
    matrix_file,
    panel_hash,
    sha,
    log,
)
from evaluate import JOBS, clusters, metric, graphfile

METHODS = ["Expression", *MODELS]
NATIVE = dict([("Expression", "hvg2000"), *NATIVE_MODELS])
METRICS = ["avg_bio", "nmi", "ari", "cell_type_asw", "batch_asw", "tech_asw"]


def save(file, rows):
    df = pd.DataFrame(rows)
    df.to_csv(R / (file + ".csv"), index=False, float_format="%.12g")
    return df


def validate_design():
    rank = pd.read_csv(R / "rank.csv", keep_default_na=False).gene.tolist()
    assert len(set(rank)) == len(rank) == json.loads((R / "preparation.json").read_text())["n_qc"]
    for k in SIZES:
        assert rank[:k] == gene_list(f"hvg{k}")
    assert rank[:5000] == gene_list("limited5000")
    voc = pd.read_csv(R / "vocabulary.csv", keep_default_na=False, index_col=0)
    shared = set(voc.index[voc.shared])
    assert [g for g in rank if g in shared][:2000] == gene_list("common2000")
    matching = pd.read_csv(R / "matches.csv", keep_default_na=False)
    overlaps = []
    for kind, lo in [("random", 0), ("added", 1000)]:
        draws = {}
        for seed in SEEDS:
            panel = f"{kind}{seed}"
            selected = gene_list(panel)
            assert selected[:lo] == rank[:lo]
            draw = selected[lo:]
            assert len(set(draw)) == len(draw) == 1000 and not set(draw) & set(rank[: lo + 1000])
            assert set(draw) <= set(rank)
            match = matching.loc[matching.panel == panel]
            assert match.control.to_list() == draw and match.hvg.to_list() == rank[lo : lo + 1000]
            draws[seed] = set(draw)
        for i, j in combinations(SEEDS, 2):
            n = len(draws[i] & draws[j])
            assert n < 1000
            overlaps.append(dict(family=kind, first=i, second=j, intersection=n, jaccard=n / (2000 - n)))
    save("draw_overlaps", overlaps)
    overlap = []
    for a, b in combinations(["nativeGPT", "nativeGF", "hvg2000", "common2000"], 2):
        sa, sb = set(gene_list(a)), set(gene_list(b))
        n = len(sa & sb)
        overlap.append(
            dict(
                first=a,
                second=b,
                n_first=len(sa),
                n_second=len(sb),
                intersection=n,
                fraction_first=n / len(sa),
                fraction_second=n / len(sb),
                jaccard=n / len(sa | sb),
            )
        )
    save("panel_overlap", overlap)


def collect():
    ids = pd.read_csv(R / "cells.csv").cell_id.to_numpy(str)
    np.testing.assert_array_equal(ids, np.load(C / "cell_ids.npy"))
    run = json.loads((R / "gpu_run.json").read_text())
    assert run["cells_sha"] == digest(ids) and run["inputs_sha"] == sha(ROOT / "inputs.sha256")
    pilot = json.loads((R / "pilot.json").read_text())
    assert pilot["run"] == run and len(pilot["timing"]) == 6
    for k, h in run["code_sha"].items():
        assert h == sha(ROOT / k), k
    hashes = {
        filename: h
        for h, filename in (line.split("  ") for line in (R / "gpu.sha256").read_text().splitlines())
    }
    assert len(hashes) == len(GPU_JOBS) == 38
    grids, rows, types, timing = [], [], [], []
    for job in JOBS:
        method, panel = job
        a, meta = load_matrix(*job, ids)
        measures = json.loads(metric(job).read_text())
        assert measures["genes_sha"] == panel_hash(panel) and measures["n"] == N
        path = matrix_file(*job)
        h = sha(path)
        assert h == measures["matrix_sha"] and meta["cells_sha"] == digest(ids)
        assert a.shape == (N, measures["dimensions"]) and graphfile(job).exists()
        if job in GPU_JOBS:
            assert h == hashes[str(path.relative_to(ROOT))] and meta["device"] == "cuda"
            assert meta["run_sha"] == sha(R / "gpu_run.json")
            assert meta["input_sha"] == sha(C / "inputs" / path.name)
            assert a.shape[1] == (512 if method == "scGPT" else 256)
        is_pca = method.endswith("PCA")
        m = method.removesuffix("PCA")
        if is_pca:
            assert meta["parent_sha"] == sha(matrix_file(m, panel)) and a.shape[1] == 30
        rep = "PCA30" if is_pca else "original"
        del a
        geom = measures["native"]
        for info in geom["by_type"]:
            types.append(dict(method=m, panel=panel, representation=rep, **info))
        base = dict(
            method=m,
            panel=panel,
            representation=rep,
            genes=measures["count"],
            dim=measures["dimensions"],
            cell_type_asw=geom["cell_type_asw"],
            batch_asw=geom["batch_asw"],
            tech_asw=geom["tech_asw"],
        )
        worker_s = 0
        for seed in SEEDS:
            grid = pd.read_csv(clusters(job, seed))
            assert len(grid) == 20 and (grid.cluster_seed == seed).all() and (grid.matrix_sha == h).all()
            assert (grid.panel == panel).all() and (grid.method == method).all()
            np.testing.assert_allclose(grid.resolution, np.arange(1, 21) / 10)
            assert np.isfinite(grid[["nmi", "ari"]]).all().all()
            grid["method"] = m
            grid["representation"] = rep
            grid["cell_type_asw"] = geom["cell_type_asw"]
            grid["avg_bio"] = (grid.nmi + grid.ari + grid.cell_type_asw) / 3
            grids.append(grid)
            worker_s += grid.seconds.iloc[0]
            for mode, row in [
                ("optimized", grid.loc[grid.nmi.idxmax()]),
                ("fixed", grid.loc[grid.resolution == CFG["fixed_resolution"]].iloc[0]),
            ]:
                rows.append(
                    dict(
                        **base,
                        selection=mode,
                        cluster_seed=seed,
                        resolution=row.resolution,
                        n_clusters=int(row.n_clusters),
                        nmi=row.nmi,
                        ari=row.ari,
                        avg_bio=row.avg_bio,
                    )
                )
        timing.append(
            dict(
                method=m,
                panel=panel,
                representation=rep,
                dim=base["dim"],
                cells=N,
                variance=meta.get("variance"),
                gpu_seconds=meta.get("seconds", 0),
                peak_allocated_MiB=meta.get("peak_allocated_MiB"),
                geometry_seconds=measures["seconds"],
                cluster_worker_seconds=worker_s,
                panel_sha=panel_hash(panel),
                matrix_sha=h,
                input_sha=meta.get("input_sha"),
            )
        )
    save("resolution_grid", pd.concat(grids))
    save("batch_by_type", types)
    save("runtimes", timing)
    raw = save("scores_by_seed", rows)
    groups = raw.groupby(["method", "panel", "representation", "selection", "genes", "dim"], sort=False)
    scores = groups[METRICS].mean()
    scores["cluster_sd"] = groups.avg_bio.std(ddof=1)
    scores["cluster_repeats"] = groups.size()
    assert (scores.cluster_repeats == 5).all() and len(scores) == 2 * len(JOBS)
    scores = save("scores", scores.reset_index())
    return scores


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


def comparisons(scores):
    primary = scores.query("representation=='original' and selection=='optimized'")
    s = primary.set_index(["method", "panel"])
    supplement = load_workbook(ROOT / "published_supplement.xlsx", data_only=True)["TableS6"]
    ref = pd.read_csv(R / "scanpy_reference.csv").set_index("method")
    base = s.loc["Expression", "hvg2000"].avg_bio
    rows = []
    for method, col in zip(METHODS, ["C", "O", "Q"]):
        a = s.loc[method, NATIVE[method]]
        b = s.loc[method, "hvg2000"]
        pub = {
            key: supplement[f"{col}{i}"].value
            for key, i in zip(["cell_type_asw", "nmi", "ari", "avg_bio"], [3, 9, 15, 21])
        }
        row = dict(
            method=method,
            source_cell=f"TableS6!{col}21",
            published=pub["avg_bio"],
            native=a.avg_bio,
            delta_published=a.avg_bio - pub["avg_bio"],
            scanpy_seed0=ref.loc[method, "avg_bio"],
            universal=b.avg_bio,
            native_sd=a.cluster_sd,
            universal_sd=b.cluster_sd,
            gap_A=base - a.avg_bio,
            gap_B=base - b.avg_bio,
            gap_A_minus_B=b.avg_bio - a.avg_bio,
            reversal=(base - a.avg_bio) * (base - b.avg_bio) < 0,
        )
        np.testing.assert_allclose(row["gap_A"] - row["gap_B"], row["gap_A_minus_B"], atol=1e-12)
        for key in ["nmi", "ari", "cell_type_asw"]:
            row["paper_" + key] = pub[key]
            row["A_" + key] = a[key]
            row["B_" + key] = b[key]
        rows.append(row)
    save("table1", rows)
    audit = pd.read_csv(R / "token_audit.csv")
    merged = primary.merge(audit.query("tech=='all'"), on=["method", "panel"], validate="one_to_one")
    assert len(merged) == len(primary) == 55
    sweep = merged.loc[merged.panel.isin([f"hvg{k}" for k in SIZES])].sort_values(["genes", "method"])
    save("sweep", sweep)
    save("vocabulary_check", merged[merged.panel.isin(["hvg2000", "common2000"])])
    limit = []
    for m in MODELS:
        for p, cap in [
            ("hvg5000", 1199 if m == "scGPT" else 2048),
            ("limited5000", CFG["lower_gene_cap"]),
        ]:
            item = merged.loc[(merged.method == m) & (merged.panel == p)].iloc[0].to_dict()
            limit.append(
                dict(
                    **item,
                    gene_cap=cap,
                    delta_from_default=item["avg_bio"] - s.loc[m, "hvg5000"].avg_bio,
                )
            )
    save("budget_check", limit)


if __name__ == "__main__":
    validate_design()
    scores = collect()
    contrasts(scores)
    comparisons(scores)
    log("All scores validated", len(scores))
