from unrated import *; B1 = (.6, .6, .3); LV = [level(x, n) for x, n in zip(SPEND, NS)]


def run(q):
    nm, b, N, seed, reps, D, how = q; A, h, m, X = data(nm); g = np.random.default_rng([17, seed, N]); k = len(h)
    if how == "population": s = g.integers(0, k, k); A, h, X = A[:, s], h[s], X[:, s]
    H = 0; F = np.zeros(4); M = comp(A, h, m); good = M < .8 - 1e-9; c = np.zeros((5,)); cc = []
    for _ in range(reps):
        if how == "others": p = g.permutation(k); u = p[40:] if N else p[:0]; p = p[:40]
        else: p, u = g.integers(0, k, 40), g.integers(0, k, N)
        a = np.array([test(A, X, h, m, b, p[:n], np.r_[p[n:], u] if N and how == "others" else u, l, g, D) for n, l in zip(NS, LV)]); f = np.where(a.any(0), a.argmax(0), 3); F += np.bincount(f[good], minlength=4); a = a.any(0)
        if how == "others": Mo = comp(A[:, p[0:0].tolist() + [i for i in range(k) if i not in set(p)]], h[[i for i in range(k) if i not in set(p)]], m); bb, gg = Mo >= 1 - 1e-9, Mo < .8 - 1e-9; c += [(a & bb).sum(), a.sum(), bb.sum(), (a & gg).sum(), gg.sum()]
        H = H + a
    return H / reps, F, M, c


def line(H, M): bad, good = M >= 1 - 1e-9, M < .8 - 1e-9; return shares(H[None], bad, good)[0]


if __name__ == "__main__":
    np.seterr(all="ignore"); w = int(sys.argv[1])
    with Pool(w) as p:
        for nm in ("freezing", "neonates"):
            for b, N in (((0, 0, 0), 0), (B1, 40), (B1, 200)):
                R = p.map(run, [(nm, b, N, s, 12 if nm == "freezing" else 15, 500, "") for s in range(10)], chunksize=1); H, M = np.mean([r[0] for r in R], 0), R[0][2]; F = sum(r[1] for r in R); bad = M >= 1 - 1e-9; near = bad & (M < 1.3); out = "%s added groups, unrated %3d | wrong %.1f, of the accepted %.1f, right %.1f | near %.1f, largest %.1f, above 5%%: %d of %d | rated patients %.1f" % ((nm, N) + tuple(line(H, M)) + (100 * H[near].mean(), 100 * H[bad].max(), (H[bad] > .05).sum(), bad.sum(), F @ NS / F.sum()))
                print(out, flush=True)
        for b, N in (((0, 0, 0), 0), (B1, 39)): c = sum(r[3] for r in p.map(run, [("neonates", b, N, s, 15, 500, "others") for s in range(10)], chunksize=1)); print("neonates, 40 rated%s, check on the 39 others | wrong %.1f, of the accepted %.1f, right %.1f" % (", 39 with outputs" if N else "", 100 * c[0] / c[2], 100 * c[0] / c[1], 100 * c[3] / c[4]), flush=True)
