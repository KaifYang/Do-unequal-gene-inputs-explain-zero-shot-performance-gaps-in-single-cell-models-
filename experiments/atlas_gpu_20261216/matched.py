import numpy as np
import pandas as pd

def matched(mean, det, ranking, seed, start, n=1000):
    z = np.column_stack([mean, det]).astype(float)
    z = (z - z.mean(0)) / z.std(0)
    bins = np.column_stack([pd.qcut(v, 5, labels=False) for v in (mean, det)])
    group = bins[:, 0] * 5 + bins[:, 1]
    target = ranking[start : start + n]
    avail = np.ones(len(z), bool)
    avail[ranking[: start + n]] = False
    rng = np.random.default_rng([seed, start])
    pool = [np.where(avail & (group == g))[0] for g in range(25)]
    assigned = {}
    deficit = []
    for g in range(25):
        ii = target[group[target] == g]
        if not len(ii):
            continue
        jj = pool[g]
        if not len(jj):
            deficit.extend(ii)
            continue
        d = ((z[ii, None] - z[jj]) ** 2).sum(2)
        for r in np.argsort(-d.min(axis=1), kind="stable"):
            candidates = np.where(avail[jj])[0]
            if not len(candidates):
                deficit.append(ii[r])
                continue
            k = min(len(candidates), 10)
            top = candidates[np.argpartition(d[r, candidates], k - 1)[:k]]
            match = jj[rng.choice(top)]
            assigned[ii[r]] = match
            avail[match] = False
    for i in deficit:
        jj = np.where(avail)[0]
        dist = np.abs(bins[jj] - bins[i]).sum(1)
        jj = jj[dist == dist.min()]
        d = ((z[jj] - z[i]) ** 2).sum(1)
        k = min(10, len(jj))
        match = jj[rng.choice(np.argpartition(d, k - 1)[:k])]
        assigned[i] = match
        avail[match] = False
    ctrl = np.array([assigned[i] for i in target])
    assert len(set(ctrl)) == n and not set(ctrl) & set(target)
    return ctrl, group, group[ctrl] != group[target]


