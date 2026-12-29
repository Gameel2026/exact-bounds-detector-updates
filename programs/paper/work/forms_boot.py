import sys, time; sys.dont_write_bytecode = True; from forms_decide import *; import json; KF = ("full", "trusted", "inferred")
def boot(s):
    Z = load("all"); P = Z["pairs"]; A, h, d = Z["A"], Z["h"], Z["d"]; KX = [A[..., 3], *ks(Z)[:2]]; g = np.random.default_rng([2027, 13, s]); n = len(h); FA = np.array([[FAMILY(v) for v in x[:2]] for x in P]); W = sets(P); m = np.bincount(g.integers(0, n, n), minlength=n); w = {}; R = {}
    for k, on in W.items(): u = np.unique(FA[on]); c = np.bincount(g.integers(0, len(u), len(u)), minlength=len(u)); t = dict(zip(u, c)); w[k] = np.array([0 if not o else t[x[0]] if x[0] == x[1] else t[x[0]] * t[x[1]] for x, o in zip(FA, on)], float)
    for _ in range(4):
        p = g.permutation(np.flatnonzero(m)); p = np.repeat(p, m[p]); Ds = tuple(draws(k, 1000, g).astype(np.float32) for k in LOOKS); q = p[:150]; a, dd = A[:, q], d[:, q]; S = points(a, h[q], dd, MAR)[..., :2]; ok = np.stack([(comp(a[:, :n_], h[q[:n_]], dd[:, :n_], MAR)[..., 1:].max(-1) < .8 - 1e-9) & (np.max([((Ds[l] @ S[:, :n_, j].T.astype(np.float32)) >= -1e-9).mean(0) for j in (0, 1)], 0) <= LV[l]) for l, n_ in enumerate(LOOKS)], 1); y = np.array([[Q.counted(a[i, :, 2], K[i, q], ok[i], Ds, LK, LV, M0, RHO) for i in range(len(A))] for K in KX]) >= 0; r = p[150:]; r = r[~np.isin(r, p[:150])]; M = comp(A[:, r], h[r], d[:, r], MAR).max(-1); bad, good = M >= 1 - 1e-9, M < .8 - 1e-9
        for k, x in w.items(): R[k] = R.get(k, 0) + np.array([[x @ (v & bad), x @ v, x @ bad, x @ (v & good), x @ good] for v in y])
    return R
if __name__ == "__main__":
    np.seterr(all="ignore"); t = time.time(); out = {}
    with Pool(6) as p: B = p.map(boot, range(300), chunksize=2)
    for k in B[0]:
        z = np.array([share_(r[k]) for r in B]) if False else np.array([np.stack([100 * r[k][:, 0] / r[k][:, 2], 100 * r[k][:, 0] / np.maximum(r[k][:, 1], 1e-9), 100 * r[k][:, 3] / r[k][:, 4]], -1) for r in B]); q = lambda x: np.nanpercentile(x, [2.5, 97.5], axis=0).T.round(1).tolist(); out[k] = {**{f: q(z[:, j]) for j, f in enumerate(KF)}, **{f + " less full": q(z[:, j] - z[:, 0]) for j, f in ((1, "trusted"), (2, "inferred"))}}; print(k, json.dumps(out[k]))
    json.dump(out, open(W_ + "forms_boot.json", "w"), indent=1); print(round(time.time() - t), "s")
