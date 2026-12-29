import sys, json, time; sys.dont_write_bytecode = True; sys.path[:0] = ["REPOSITORY", "STUDY/paper/work"]
import numpy as np, table2 as T; from multiprocessing import Pool
def block(q):
    c, seed, lv = q; Z = T.data(); A, d, h = Z["changes"], Z["outside"], Z["hours"]; keep = Z["hours"] * .25 / c if False else h; w = 1 / (1 + h / c)
    def M(B, i): r = w[i] / (d[:, i] * w[i]).sum(1, keepdims=True); K = B[..., 3]; v = np.where(K > 0, 1 / (1 + (np.maximum(K, 1) - 1) * T.RHO), 0); q_ = (v * K).sum(1); return np.max([np.divide((v * B[..., 2]).sum(1), q_, out=np.zeros_like(q_), where=q_ > 0) / T.MARGIN[0], (B[..., 1] * r).sum(1) / T.MARGIN[1], (B[..., 0] * r).sum(1) / T.MARGIN[2]], 0)
    X = [(T.score(A[..., 2], A[..., 3], 1)).astype(np.float32), (w * (A[..., 1] / T.MARGIN[1] - d)).astype(np.float32), (w * (A[..., 0] / T.MARGIN[2] - d)).astype(np.float32)]; g = np.random.default_rng([2027, seed]); R = []; O = []
    for _ in range(80):
        p = g.permutation(len(h)); at = np.zeros(len(A), bool); D = []
        for n in T.LOOKS: D.append(T.groups(n, g)); T.groups(len(h) - n, g)
        for n in (10, 20): T.groups(n, g); T.groups(len(h) - n, g)
        for l, n in enumerate(T.LOOKS): s = p[:n]; at |= (M(A[:, s], s) < .8 - 1e-9) & ((D[l] @ X[0][:, s].T + 1 - T.MARGIN[0] >= -1e-6).mean(0) <= lv[l] + 1e-12) & ((D[l] @ X[1][:, s].T >= -1e-9).mean(0) <= lv[l]) & ((D[l] @ X[2][:, s].T >= -1e-9).mean(0) <= lv[l])
        R.append(at); O.append(M(A[:, p[150:]], p[150:]))
    return np.array(R), np.array(O), M(A, np.arange(len(h)))
if __name__ == "__main__":
    np.seterr(all="ignore"); t = time.time(); lv = T.levels(); P = T.data()["pairs"]; h = T.data()["hours"]; new = lambda v: v[0] != "v" and not v.startswith("ArNet"); k = np.array([int(new(x[0])) + int(new(x[1])) for x in P]) == 0; J = [(c, s, lv) for c in (.05, .25, 1., 4.) for s in range(6)]; out = {"hours": np.percentile(h, [0, 5, 50, 95, 100]).round(2).tolist()}; print(out)
    with Pool(6) as p: R = p.map(block, J, chunksize=1)
    base = R[6][2]
    for i, c in enumerate((.05, .25, 1., 4.)): a, m = (np.concatenate([x[j] for x in R[6 * i:6 * i + 6]])[:, k] for j in (0, 1)); b, g = m >= 1 - 1e-9, m < .8 - 1e-9; f = R[6 * i][2]; out[str(c)] = dict(wrong=100 * (a & b).sum() / b.sum(), among=100 * (a & b).sum() / a.sum(), right=100 * (a & g).sum() / g.sum(), side=int(((f >= 1) != (base >= 1)).sum()), change=float(np.abs(f - base)[(base > .5) & (base < 2)].max())); print(c, out[str(c)])
    json.dump(out, open("STUDY/paper/work/hours_weight.json", "w"), indent=1); print(round(time.time() - t), "s")
