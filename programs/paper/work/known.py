import sys, os, json, time; sys.dont_write_bytecode = True; R_ = "STUDY/"; W_ = R_ + "paper/work/"; sys.path[:0] = ["REPOSITORY"]
import numpy as np, table2 as T; from multiprocessing import Pool
def parts(A, h, d): w = 1 / (1 + h / .25); r = w / (d * w).sum(1, keepdims=True); K = A[..., 3]; v = np.where(K > 0, 1 / (1 + (np.maximum(K, 1) - 1) * T.RHO), 0); q = (v * K).sum(1); return np.stack([np.divide((v * A[..., 2]).sum(1), q, out=np.zeros_like(q), where=q > 0) / T.MARGIN[0], (A[..., 1] * r).sum(1) / T.MARGIN[1], (A[..., 0] * r).sum(1) / T.MARGIN[2]], 1)
def one(q):
    seed, lv, number = q; Z = T.data(); A, d, h = Z["changes"], Z["outside"], Z["hours"]; w = 1 / (1 + h / .25); X = [T.score(A[..., 2], A[..., 3], 1).astype(np.float32), (w * (A[..., 1] / T.MARGIN[1] - d)).astype(np.float32), (w * (A[..., 0] / T.MARGIN[2] - d)).astype(np.float32)]; g = np.random.default_rng([2027, 41, seed]); out = np.zeros((4, len(A)), int); n = len(h)
    for _ in range(number):
        p = g.integers(0, n, 150); at = np.zeros((4, len(A)), bool)
        for l, k in enumerate(T.LOOKS):
            s = p[:k]; D = T.groups(k, g); guard = parts(A[:, s], h[s], d[:, s]) < .8 - 1e-9; S = [D @ x[:, s].T for x in X]; f = [(S[0] + 1 - T.MARGIN[0] >= -1e-6).mean(0) <= lv[l] + 1e-12, (S[1] >= -1e-6).mean(0) <= lv[l] + 1e-12, (S[2] >= -1e-6).mean(0) <= lv[l] + 1e-12, (S[0] >= -1e-6).mean(0) <= lv[l] + 1e-12]; G = guard.all(1); at[0] |= G & f[0] & f[1] & f[2]; at[1] |= G & f[3] & f[1] & f[2]
        out += at
    return out
if __name__ == "__main__":
    np.seterr(all="ignore"); t = time.time(); N = 200; lv = T.levels(); Z = T.data(); A, d, h, P = Z["changes"], Z["outside"], Z["hours"], Z["pairs"]
    with Pool(6) as p: R = sum(p.map(one, [(s, lv, N) for s in range(6)], chunksize=1))
    acc = 100 * R / (6 * N); C = parts(A, h, d); M = C.max(1); part = C.argmax(1); new = lambda v: v[0] != "v" and not v.startswith("ArNet"); kind = np.array([int(new(x[0])) + int(new(x[1])) for x in P]); w = 1 / (1 + h / .25); v = np.where(A[..., 3] > 0, 1 / (1 + (np.maximum(A[..., 3], 1) - 1) * T.RHO), 0); B = [v * A[..., 2], w * A[..., 1], w * A[..., 0]]; eff = np.array([np.abs(B[c][i]).sum() ** 2 / max((B[c][i] ** 2).sum(), 1e-12) for i, c in enumerate(part)]); top = np.array([np.sort(np.abs(B[c][i]))[-5:].sum() / max(np.abs(B[c][i]).sum(), 1e-12) for i, c in enumerate(part)])
    np.savez(W_ + "known.npz", acc=acc, M=M, C=C, part=part, kind=kind, eff=eff, top=top, pairs=P); print(6 * N, "draws", round(time.time() - t), "s")
    for g_, on in (("earlier", kind == 0), ("new", kind == 2), ("mixed", kind == 1)):
        print(g_, "negative M", (M[on] < 0).sum())
        for lo, hi in ((-9, .8), (.8, 1), (1, 1.1), (1.1, 1.3), (1.3, 1.6), (1.6, 3), (3, 1e9)):
            m = on & (M >= lo) & (M < hi)
            if m.sum(): print("  M %.1f-%.1f pairs %3d accepted %.1f highest %.1f | no artificial patient %.1f" % (lo, hi, m.sum(), acc[0][m].mean(), acc[0][m].max(), acc[1][m].mean()))
        for c, nm in enumerate(("lost", "false events", "false time")):
            m = on & (M >= 1) & (M < 1.6) & (part == c)
            if m.sum(): print("  1-1.6", nm, m.sum(), "accepted %.1f highest %.1f, without artificial %.1f, effective patients %.1f, five largest %.0f%%, median M %.2f" % (acc[0][m].mean(), acc[0][m].max(), acc[1][m].mean(), np.median(eff[m]), 100 * np.median(top[m]), np.median(M[m])))
    for i in np.flatnonzero((M >= 1) & (M < 1.6) & (kind == 0)): print(P[i], np.round(C[i], 2), part[i], "%.1f %.1f eff %.1f top5 %.2f" % (acc[0][i], acc[1][i], eff[i], top[i]))
