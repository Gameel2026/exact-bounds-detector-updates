import os, sys, time, numpy as np
from multiprocessing import Pool
from scipy.stats import norm, t as student
HERE = os.path.dirname(os.path.abspath(__file__)); LOOKS = (40, 80, 120, 150); MARGIN = np.array([.05, 1 / 24, .25]); RHO = .124; GROUPS = 1000; C = {}


def data():
    if not C: Z = np.load(HERE + "/data/counts.npz"); C.update({k: Z[k] for k in Z.files})
    return C


def levels(a=.05, m=400000):
    n = np.array(LOOKS, float); g = np.random.default_rng(1); w = np.cumsum(g.standard_normal((m, 4)) * np.sqrt(np.diff(np.r_[0, n])), 1) / np.sqrt(n); lo, hi = 1., 6.; f = lambda z: z * np.sqrt(n[-1] / n)
    for _ in range(40): c = (lo + hi) / 2; lo, hi = (c, hi) if (w > f(c)).any(1).mean() > a else (lo, c)
    return [norm.cdf(-np.sqrt(k / (k - 1)) * student.ppf(1 - x, k - 1)) for x, k in zip(norm.sf(f(hi)), n)]


def groups(n, g): return np.stack([np.bincount(g.integers(0, n, n), minlength=n) for _ in range(GROUPS)]).astype(np.float32)


def score(L, K, c): return np.where(K > 0, (L - c * MARGIN[0] * K) / np.where(K > 0, 1 - RHO + RHO * K, 1), 0)


def M(A, h, d):
    w = 1 / (1 + h / .25); r = w / (d * w).sum(1, keepdims=True); K = A[..., 3]; v = np.where(K > 0, 1 / (1 + (np.maximum(K, 1) - 1) * RHO), 0); q = (v * K).sum(1); return np.max([np.divide((v * A[..., 2]).sum(1), q, out=np.zeros_like(q), where=q > 0) / MARGIN[0], (A[..., 1] * r).sum(1) / MARGIN[1], (A[..., 0] * r).sum(1) / MARGIN[2]], 0)


def block(q):
    seed, lv, number = q; Z = data(); A, d, h = Z["changes"], Z["outside"], Z["hours"]; w = 1 / (1 + h / .25); e = Z["events_per_shared"][:, None]; KS = (A[..., 3], Z["confirmed"] + Z["shared"], Z["confirmed"] + e * Z["shared"]); T = [(w * (A[..., 0] / MARGIN[2] - d)).astype(np.float32), (w * (A[..., 1] / MARGIN[1] - d)).astype(np.float32)]; L = A[..., 2]; X = [score(L, K, 1).astype(np.float32) for K in KS]; G = [score(L, K, .8) for K in KS]; g = np.random.default_rng([2027, seed]); out = []; rest = []
    for _ in range(number):
        p = g.permutation(len(h)); at = np.full((3, len(A)), -1, np.int8); D = []
        for n in LOOKS: D.append(groups(n, g)); groups(len(h) - n, g)
        for n in (10, 20): groups(n, g); groups(len(h) - n, g)
        for l, n in enumerate(LOOKS):
            s = p[:n]; B = A[:, s].copy(); B[..., 2:] = 0; ok = (M(B, h[s], d[:, s]) < .8 - 1e-9) & (np.max([(D[l] @ x[:, s].T >= -1e-9).mean(0) for x in T], 0) <= lv[l])
            for j in range(3): k = ok & (G[j][:, s].sum(1) < -1e-9) & ((D[l] @ X[j][:, s].T + 1 - MARGIN[0] >= -1e-6).mean(0) <= lv[l] + 1e-12); at[j][k & (at[j] < 0)] = l
        out.append(at); r = p[150:]; rest.append(M(A[:, r], h[r], d[:, r]))
    return np.array(out), np.array(rest)


def main():
    t = time.time(); lv = levels()
    with Pool(min(6, os.cpu_count() or 1)) as p: R = p.map(block, [(s, lv, 80) for s in range(6)], chunksize=1)
    at, m = (np.concatenate([r[j] for r in R]) for j in (0, 1)); S = np.load(HERE + "/data/decisions.npz"); P = data()["pairs"]; new = lambda v: v[0] != "v" and not v.startswith("ArNet"); kind = np.array([int(new(x[0])) + int(new(x[1])) for x in P]); names = ("earlier", "earlier against new", "new"); H = [x.rstrip("\n").split(",") for x in open(HERE + "/data/hours.csv", encoding="utf-8")]; mean = {(k, c): np.mean([float(r[H[0].index(c)]) for r in H[1:] if r[0] == k]) for k in names for c in H[0][4:]}; n = np.bincount(kind); bad, good = m >= 1 - 1e-9, m < .8 - 1e-9
    print("%-22s %-24s %10s %24s %11s %8s" % ("pairs", "method", "wrong", "accepted beyond margin", "right", "hours"))
    for nm, on in (("earlier detectors", kind == 0), ("new detectors", kind == 2), ("all pairs", kind >= 0)):
        for c, j in (("full rating", 0), ("exact bounds", 0), ("shared output inferred", 2), ("shared output trusted", 1)): a, b, g = at[:, j][:, on] >= 0, bad[:, on], good[:, on]; x = mean[names[0 if nm[0] == "e" else 2], c] if nm[0] != "a" else sum(n[i] * mean[names[i], c] for i in range(3)) / n.sum(); print("%-22s %-24s %10.1f %24.1f %11.1f %8.1f" % ("%s, %d" % (nm, on.sum()), c, 100 * (a & b).sum() / b.sum(), 100 * (a & b).sum() / a.sum(), 100 * (a & g).sum() / g.sum(), x))
    same = [(at[:, j] == S["decided"][:, j]).mean() for j in range(3)]; print("decisions equal to the stored ones: full rating %.4f, trusted %.4f, inferred %.4f | M equal: %s | %d s" % (*same, np.allclose(m, S["M"]), time.time() - t))


if __name__ == "__main__": main()
