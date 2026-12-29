import sys; sys.path[:0] = ["STUDY/af/final", "STUDY/af/test"]; import collections; from decide import *; import dev
GR = np.round(np.arange(-1.5, .81, .1), 2); SIZES = {"neonates": (20, 40), "freezing": (20, 40), "atrial fibrillation": (20, 40, 80, 150)}
def get(nm):
    if nm not in G_:
        if nm == "atrial fibrillation": A, X, h, d, c, C = load("final_reserve"); G_[nm] = A, h, d, MAR, X
        else: G_[nm] = dev.data(nm)
    return G_[nm]
def job(q):
    nm, s, reps = q; A, h, d, m, X = get(nm); g = np.random.default_rng([78, s]); R = collections.defaultdict(float); f = lambda i: comp(A[:, i], h[i], d[:, i], m).max(-1); Z_ = SIZES[nm]; Z_ = tuple(n for n in Z_ if n <= len(h) - 20)
    for _ in range(reps):
        p = g.permutation(len(h)); o = tests(A, X, h, d, m, p[:max(Z_)], p[max(Z_):], g, Z_); Mo = f(p[max(Z_):]); bad, good = Mo >= 1 - 1e-9, Mo < .8 - 1e-9; cnt = lambda a: np.array([(a & bad).sum(), a.sum(), bad.sum(), (a & good).sum(), good.sum()], float)
        for n in Z_:
            M = f(p[:n]); R[n, "layer"] = R[n, "layer"] + cnt(o[n]["patients"])
            for t in GR: R[n, t] = R[n, t] + cnt(M < t)
    return nm, len(h), dict(R)
if __name__ == "__main__":
    np.seterr(all="ignore"); J = [(nm, s, 12 if nm != "freezing" else 25) for nm in SIZES for s in range(6)]
    with Pool(3) as p: Q = p.map(job, J, chunksize=1)
    for nm in SIZES:
        q = [r for r in Q if r[0] == nm]; T = {k: sum(r[2][k] for r in q) for k in q[0][2]}; sh = lambda t: 100 * np.array([t[0] / t[2], t[0] / max(t[1], 1), t[3] / t[4]]); print(nm, q[0][1], "patients")
        for n in sorted({k[0] for k in T}): L = sh(T[n, "layer"]); G = np.array([sh(T[n, t]) for t in GR]); i = np.interp(L[0], G[:, 0], GR); r = np.interp(L[0], G[:, 0], G[:, 2]); i2 = np.interp(L[1], G[:, 1], GR); print("   %3d patients: layer wrong %.1f / %.1f right %.1f | fixed limit with the same wrong share %.2f, right %.1f | same share of the accepted %.2f, right %.1f |" % (n, *L, i, r, i2, np.interp(i2, GR, G[:, 2])), "fixed 0.3: %.1f / %.1f / %.1f, fixed 0.5: %.1f / %.1f / %.1f" % (*G[list(GR).index(.3)], *G[list(GR).index(.5)]))
