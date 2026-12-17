"""Verify outputs on shared storage and write the receipts used by the CPU scorer."""
import json
import numpy as np
from common import C, ROOT, R, GPU_JOBS, N, atomic, digest, dump, load_matrix, matrix_file, sha


def main():
    ids = np.load(C / "cell_ids.npy")
    run_digest = sha(R / "gpu_run.json")
    records = []
    for method, panel in GPU_JOBS:
        name = f"{method}_{panel}.json"
        proof = json.loads((ROOT / "checks" / name).read_text())
        ready = json.loads((ROOT / "ready" / name).read_text())
        output = matrix_file(method, panel)
        assert proof["job"] == [method, panel] and proof["cells"] == N
        assert sha(output) == proof["sha"]
        _, meta = load_matrix(method, panel, ids)
        assert meta["cells_sha"] == digest(ids) and meta["device"] == "cuda"
        assert meta["input_sha"] == proof["input_sha"] == ready["sha"]
        assert meta["run_sha"] == proof["run_sha"] == run_digest
        dump(ROOT / "received" / name, proof)
        records.append(f"{proof['sha']}  {output.relative_to(ROOT)}\n")
    atomic(R / "gpu.sha256", lambda path: path.write_text("".join(records)))


if __name__ == "__main__":
    main()
