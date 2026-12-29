import sys, os; ROOT = "STUDY/"; sys.path[:0] = [ROOT + "patients"]
import numpy as np; from cohort import draws, level, RHO_, H0_
from scipy.stats import norm


def rising(N, a=.05, m=400000):
    N = np.asarray(N, float); g = np.random.default_rng(1); w = np.cumsum(g.standard_normal((m, len(N))) * np.sqrt(np.diff(np.r_[0, N])), 1) / np.sqrt(N); lo, hi = 1., 6.; f = lambda z: z * np.sqrt(N[-1] / N)
    for _ in range(40): c = (lo + hi) / 2; lo, hi = (c, hi) if (w > f(c)).any(1).mean() > a else (lo, c)
    return norm.sf(f(hi))


def comp(A, h, d, m):
    g = 1 / (1 + h / H0_); r = g / (d * g).sum(-1, keepdims=True); K = A[..., 3]; v = (K > 0) / (1 + (np.maximum(K, 1) - 1) * RHO_); q = (v * K).sum(-1); return np.stack([np.divide((v * A[..., 2]).sum(-1), q, out=np.zeros_like(q), where=q > 0) / m[0], (A[..., 1] * r).sum(-1) / m[1], (A[..., 0] * r).sum(-1) / m[2]], -1)


def score(A, h, d, m): w = 1 / (1 + h / H0_); K = A[..., 3]; return np.stack([w * (A[..., 0] / m[2] - d), w * (A[..., 1] / m[1] - d), (K > 0) / (1 + (np.maximum(K, 1) - 1) * RHO_) * (A[..., 2] - (m[0] - 1e-7) * K)], -1)


def proxy(X, h, m, b, only=False): w = 1 / (1 + h / H0_); n = np.maximum((X[..., 4] + X[..., 5]) / 2, 1); return np.stack([b[0] * w * X[..., 0] / m[2], b[1] * w * ((X[..., 3] - X[..., 2]) if only else X[..., 1]) / m[1], b[2] * (X[..., 2] - X[..., 3]) / (1 + RHO_ * (n - 1))], -1)


def tests(A, X, h, d, m, p, u, g, looks, D=1000, slopes=(.6, .6, .3), lost=1., false=0., only=False):
    S = score(A[:, p], h[p], d[:, p], m); z = proxy(X[:, p], h[p], m, slopes, only); zu = proxy(X[:, u], h[u], m, slopes, only); out = {}; LV = rising_(tuple(looks))
    for i, n in enumerate(looks):
        ok = comp(A[:, p[:n]], h[p[:n]], d[:, p[:n]], m).max(-1) < .8 - 1e-9; C = draws(n, D, g).astype(np.float32); w = 1 / (1 + h[p[:n]] / H0_); e = [false * w.mean() / m[2] * 1., false * w.mean() / m[1], lost * (1 - m[0])]
        T = [C @ S[:, :n, j].T.astype(np.float32) for j in range(3)]; q = np.max([(T[j] + e[j] >= -1e-9).mean(0) for j in range(3)], 0); q0 = np.max([(T[j] >= -1e-9).mean(0) for j in range(3)], 0); uu = np.r_[p[n:], u]; N = len(uu)
        if N: r = n / (n + N); U = draws(N, D, g).astype(np.float32); Zu = np.concatenate([z[:, n:], zu], 1); q2 = np.max([(T[j] - (1 - r) * (C @ z[:, :n, j].T.astype(np.float32)) + r * (U @ Zu[..., j].T.astype(np.float32)) + e[j] >= -1e-9).mean(0) for j in range(3)], 0)
        else: q2 = q
        out[n] = dict(guard=ok, patients=ok & (q <= level(.05, n)), bare=ok & (q0 <= level(.05, n)), unrated=ok & (q2 <= level(.05, n)), look=ok & (q <= level(LV[i], n)), look_u=ok & (q2 <= level(LV[i], n)), look_b=ok & (q0 <= level(LV[i], n)))
    for a, b in (("look", "added"), ("look_u", "added unrated"), ("look_b", "added bare")): out[a] = np.any([out[n][a] for n in looks], 0)
    out["first"] = np.where(out["look"], np.argmax([out[n]["look"] for n in looks], 0), len(looks)); return out


CACHE = {}
def rising_(L_):
    if L_ not in CACHE: CACHE[L_] = rising(L_)
    return CACHE[L_]


def shares(a, bad, good): a = np.asarray(a, float); return 100 * np.array([(a * bad).sum() / max(bad.sum(), 1), (a * bad).sum() / max(a.sum(), 1e-9), (a * good).sum() / max(good.sum(), 1)])
