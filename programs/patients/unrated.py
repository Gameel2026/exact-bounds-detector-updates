import os, sys; HERE1 = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE1, HERE1 + "/neonates"]
from main import *; from cohort import load; from multiprocessing import Pool


def data(nm):
    X = np.load(HERE1 + "/proxy_%s.npz" % nm)["X"]
    if nm == "freezing": A, h, _ = load(); return A, h, np.array([.05, 2., 240.]), X
    Q = np.load(HERE1 + "/neonates/pairs.npz"); A = Q["A"].copy(); A[..., 0] /= 60; X = X.copy(); X[..., 0] /= 60; return A, Q["h"], np.array([.05, .36, 1.3]), X


def proxy(X, h, m, b): w = 1 / (1 + h / H0_); n = np.maximum((X[..., 4] + X[..., 5]) / 2, 1); return np.stack([b[0] * w * X[..., 0] / m[2], b[1] * w * X[..., 1] / m[1], b[2] * (X[..., 2] - X[..., 3]) / (1 + RHO_ * (n - 1))], -1)


def test(A, X, h, m, b, p, u, a, g, D, extra=1., point=True):
    n, N = len(p), len(u); S, z = score(A[:, p], h[p], m), proxy(X[:, p], h[p], m, b); C = draws(n, D, g).astype(np.float32); r = n / (n + N); zu = proxy(X[:, u], h[u], m, b); U = draws(N, D, g).astype(np.float32) if N else None; bad = []; M = comp(A[:, p], h[p], m)
    for j in range(3):
        t = C @ (S[..., j] - (1 - r) * z[..., j]).T.astype(np.float32)
        if N: t = t + r * (U @ zu[..., j].T.astype(np.float32))
        bad.append((t + (extra * (1 - m[0]) if j == 2 else 0) >= -1e-9).mean(0) <= a)
    ok = M < .8 - 1e-9
    if not point:
        K = A[:, p, 3]; w = 1 / (1 + h[p] / H0_); f = np.stack([w * h[p] * np.ones_like(K), w * h[p] * np.ones_like(K), (K > 0) / (1 + (np.maximum(K, 1) - 1) * RHO_) * m[0] * K], -1); t = (S + .2 * f - (1 - r) * z).sum(1) + (r * zu.sum(1) if N else 0); ok = (M < 1 - 1e-9) & (t < -1e-9).all(-1)
    return ok & bad[0] & bad[1] & bad[2]


def job(q):
    nm, b, n, N, seed, reps, point, D = q; A, h, m, X = data(nm); g = np.random.default_rng([91, seed, n, N]); H = 0; k = len(h)
    for _ in range(reps): H = H + test(A, X, h, m, b, g.integers(0, k, n), g.integers(0, k, N), level(.05, n), g, D, point=point)
    return H / reps


def show(p, nm, b, n, N, point=True, reps=20, jobs=6, D=500):
    A, h, m, X = data(nm); M = comp(A, h, m); bad, good = M >= 1 - 1e-9, M < .8 - 1e-9; H = np.mean(p.map(job, [(nm, b, n, N, s, reps, point, D) for s in range(jobs)], chunksize=1), 0); s = shares(H[None], bad, good)[0]; near = bad & (M < 1.3); print("%-9s slopes %s rated %3d unrated %3d %-16s | wrong %.1f, of the accepted %.1f, near %.1f, largest %.1f, above 5%%: %3d | right %.1f" % (nm, b, n, N, "M of the group" if point else "adjusted M", s[0], s[1], 100 * H[near].mean(), 100 * H[bad].max(), (H[bad] > .05).sum(), s[2]), flush=True); return H


if __name__ == "__main__":
    np.seterr(all="ignore")
    with Pool(6) as p:
        for b in ((0, 0, 0), (.6, .6, 0), (.6, .6, .3), (.6, .6, .6), (1, 1, 0)):
            for n in (20, 40): show(p, "freezing", b, n, 200)
        for b in ((0, 0, 0), (.6, .6, .3)):
            for n in (20, 40): show(p, "freezing", b, n, 200, False)
