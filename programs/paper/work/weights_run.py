import sys, os, time, json; sys.dont_write_bytecode = True; R_ = "STUDY/"; sys.path[:0] = [R_ + "af/rule", R_ + "af/final"]
from run import *; import rules as RU; from rules import tests, rising_, level; from multiprocessing import Pool; W_ = R_ + "paper/work/"; RHOS = (0., .124, .30, 1.); F_ = np.load(AF + "final/final_reserve.npz"); A, h, d, X = (F_[k] for k in ("A", "h", "d", "X")); L, K = A[..., 2], A[..., 3]; w = 1 / (1 + h / .25)
def Mof(ix, rho): v = (K[:, ix] > 0) / (1 + (np.maximum(K[:, ix], 1) - 1) * rho); q = (v * K[:, ix]).sum(1); l = np.divide((v * L[:, ix]).sum(1), q, out=np.zeros(len(A)), where=q > 0) / .05; b = (w * d)[:, ix].sum(1); return np.max([l, (w * A[..., 1])[:, ix].sum(1) * 24 / b, (w * A[..., 0])[:, ix].sum(1) * 4 / b], 0)
def lost(rho): return (K > 0) / (1 + (np.maximum(K, 1) - 1) * rho) * (L - (.05 - 1e-7) * K)
FT = np.stack([w * (A[..., 0] / .25 - d), w * (A[..., 1] * 24 - d)], -1).astype(np.float32); SL = np.stack([lost(r) for r in RHOS], -1).astype(np.float32); LVX = [level(a, n) for a, n in zip(rising_(tuple(LOOKS)), LOOKS)]
def judge(q, Cs, rhos=range(len(RHOS))):
    out = np.zeros((len(rhos), len(A)), bool); at = np.full((len(rhos), len(A)), -1, np.int8)
    for l, n in enumerate(LOOKS):
        s = q[:n]; C = Cs[l]; e = np.max([(C @ FT[:, s, j].T >= -1e-9).mean(0) for j in (0, 1)], 0) <= LVX[l]
        for a, r in enumerate(rhos): ok = e & ((C @ SL[:, s, r].T + .95 >= -1e-9).mean(0) <= LVX[l]) & (Mof(s, RHOS[r]) < .8 - 1e-9); at[a][ok & (at[a] < 0)] = l
    return at
def one(z):
    s, blk = z; g = np.random.default_rng([2027, s]); cap = []; orig = RU.draws; out = []
    def draw(n, D, g_): c = orig(n, D, g_); cap.append(c); return c
    RU.draws = draw
    for i in range(80):
        p = g.permutation(np.arange(329)); cap.clear(); tests(A[:1], X[:1], h, d[:1], MAR, p[:150], p[150:], g, LOOKS, slopes=SLOPES, only=True); Cs = [cap[2 * i].astype(np.float32) for i in range(4)]; tests(A[:1], X[:1], h, d[:1], MAR, p[:150], p[150:], g, (10, 20), slopes=SLOPES, only=True); q = p[:150]; at = judge(q, Cs); G = np.random.default_rng([77, s, i]); big = judge(q, [orig(n, 10000, G).astype(np.float32) for n in LOOKS], (1,)) if i % 4 == 0 else at[1:2]; again = judge(q, [orig(n, 1000, G).astype(np.float32) for n in LOOKS], (1,)); out.append((at, np.stack([Mof(p[150:], r) for r in RHOS]), np.stack([Mof(q, r) for r in RHOS]), big[0], again[0], i % 4 == 0))
    return [np.array(v) for v in zip(*out)]
if __name__ == "__main__":
    np.seterr(all="ignore"); t = time.time()
    with Pool(4) as p: R = p.map(one, [(s, 0) for s in range(6)], chunksize=1)
    at, M, MR, big, again, isb = (np.concatenate([r[j] for r in R]) for j in range(6)); F = np.load(RULE + "final/first_run.npz"); P = F_["pairs"]; new = lambda v: v[0] != "v" and not v.startswith("ArNet"); o = np.array([not new(x[0]) and not new(x[1]) for x in F["pairs"]]); print("main run equal", (at[:, 1] == F["at"][:, 0][:, o]).all()); rel = [i for i in range(len(P)) if P[i][0] == "v2.1" and P[i][1] == "v2.2"][0]; out = {}
    rate = lambda a, m: (100 * (a & (m >= 1 - 1e-9)).sum() / (m >= 1 - 1e-9).sum(), 100 * (a & (m >= 1 - 1e-9)).sum() / a.sum(), 100 * (a & (m < .8 - 1e-9)).sum() / (m < .8 - 1e-9).sum())
    for j, r in enumerate(RHOS): a = Mof(np.arange(329), r); out["w%d" % j] = dict(rho=r, beyond=int((a >= 1).sum()), rates=rate(at[:, j] >= 0, M[:, j]), relM=float(a[rel]), relacc=100 * float((at[:, j, rel] >= 0).mean()), against=rate(at[:, j] >= 0, M[:, 1])); print(out["w%d" % j])
    out["k"] = [int(np.floor(1000 * v + 1e-9)) for v in LVX]; out["levels"] = [float(v) for v in LVX]; out["k10000"] = [int(np.floor(10000 * v + 1e-9)) for v in LVX]; out["looks"] = [100 * float((at[:, 1] == l).mean()) for l in range(4)]; out["big"] = rate(big[isb] >= 0, M[isb, 1]); out["small_same"] = rate(at[isb, 1] >= 0, M[isb, 1]); out["equal_big"] = 100 * float(((big[isb] >= 0) == (at[isb, 1] >= 0)).mean()); out["equal_again"] = 100 * float(((again >= 0) == (at[:, 1] >= 0)).mean()); out["again"] = rate(again >= 0, M[:, 1]); out["divisions_big"] = int(isb.sum())
    r = []; 
    for i in range(len(A)):
        k = K[i]; m = k > 0; k = k[m]; q = np.abs(L[i][m]) / k
        if np.abs(L[i][m]).sum() < 10: continue
        T = k.sum(); pb = (q * k).sum() / T; b = (k * (q - pb) ** 2).sum() / (len(k) - 1); v = (k * q * (1 - q)).sum() / (T - len(k)); n1 = (T - (k ** 2).sum() / T) / (len(k) - 1); r.append((b - v) / (b + (n1 - 1) * v))
    out["rho_af"] = [len(r), *np.percentile(r, [25, 50, 75])]; json.dump(out, open(W_ + "weights_run.json", "w"), indent=1, default=float); print({k: v for k, v in out.items() if k[0] != "w"}); print(round(time.time() - t), "s")
