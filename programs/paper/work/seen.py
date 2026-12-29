import sys, json, time; sys.dont_write_bytecode = True; W = "STUDY/paper/work/"; sys.path[:0] = ["REPOSITORY"]
import numpy as np, table2 as T; from multiprocessing import Pool; from scipy.stats import rankdata
def block(seed):
    Z = T.data(); A, d, h = Z["changes"], Z["outside"], Z["hours"]; e = Z["events_per_shared"][:, None]; g = np.random.default_rng([2027, seed]); R = []
    for _ in range(80):
        p = g.permutation(len(h)); s = p[:150]
        for n in T.LOOKS: T.groups(n, g); T.groups(len(h) - n, g)
        for n in (10, 20): T.groups(n, g); T.groups(len(h) - n, g)
        row = [T.M(A[:, s], h[s], d[:, s])]
        for q in (1, e): B = A[:, s].copy(); B[..., 3] = (Z["confirmed"] + q * Z["shared"])[:, s]; row.append(T.M(B, h[s], d[:, s]))
        R.append(row)
    return np.array(R)
if __name__ == "__main__":
    np.seterr(all="ignore"); t = time.time()
    with Pool(6) as p: R = np.concatenate(p.map(block, range(6), chunksize=1))
    assert np.allclose(R[:, 0], np.load(W + "rated.npy")); a = np.load(W + "forms_decide.npz")["at"] >= 0; P = T.data()["pairs"]; new = lambda v: v[0] != "v" and not v.startswith("ArNet"); k = np.array([int(new(x[0])) + int(new(x[1])) for x in P]); out = {}
    for g, on in (("old", k == 0), ("new", k == 2), ("mix", k == 1), ("all", k >= 0)):
        for j, f in ((1, "trust"), (2, "inf")):
            for lo, hi in ((-99, .5), (.5, .8), (.8, 1.3), (1.3, 1e9), (.5, 1.3)): m = (R[:, j] >= lo) & (R[:, j] < hi) & on; out[f"{g}.{f}.{lo}-{hi}"] = [int(m.sum()), 100 * float((a[:, j][m] == a[:, 0][m]).mean()), 100 * float((a[:, j][m] & ~a[:, 0][m]).mean())]
    for x, y in out.items(): print(x, np.round(y, 2))
    Z = np.load(W + "known.npz"); c, M, e, tr = Z["acc"][0], Z["M"], Z["eff"], np.array(["training" in x[2] for x in P])
    for nm, m in (("44 pairs", (M >= 1) & (M < 1.6)), ("without training", (M >= 1) & (M < 1.6) & ~tr)):
        r = [rankdata(v[m]) for v in (c, e, M)]; C = np.corrcoef(r); q = (C[0, 1] - C[0, 2] * C[1, 2]) / np.sqrt((1 - C[0, 2] ** 2) * (1 - C[1, 2] ** 2)); out["rank " + nm] = [int(m.sum()), float(C[0, 1]), float(C[0, 2]), float(q)]; print(nm, out["rank " + nm])
    json.dump(out, open(W + "seen.json", "w"), indent=1); print(round(time.time() - t), "s")
