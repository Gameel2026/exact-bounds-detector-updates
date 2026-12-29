import sys, time, json; sys.path[:0] = ["STUDY/af/final", "STUDY/af/test"]; from base import *; from rules import *; from multiprocessing import Pool
KEYS = ("guard", "bare", "patients", "unrated"); G_ = {}


def load(name):
    if name not in G_: Z = np.load(AF + "final/%s.npz" % name); G_[name] = (Z["A"], Z["X"], Z["h"], Z["d"], Z["who"][:, 0], Z["pairs"][:, 2])
    return G_[name]


def go(q):
    name, seed, reps, f, looks, sizes, home, gone = q; A, X, h, d, c, _ = load(name); m = MAR * f; g = np.random.default_rng([2027, seed]); live = np.setdiff1d(np.arange(len(h)), gone); top = max(looks); pool = live if home is None else live[c[live] == home]; away = None if home is None else live[c[live] != home]; T = {}; used = 0; Mall = comp(A[:, live], h[live], d[:, live], m).max(-1)
    for _ in range(reps):
        p = g.permutation(pool); p, rest = p[:top], (p[top:] if home is None else away); o = tests(A, X, h, d, m, p, rest, g, looks, slopes=SLOPES, only=True); small = tests(A, X, h, d, m, p, rest, g, sizes, slopes=SLOPES, only=True) if sizes else {}; Mo = comp(A[:, rest], h[rest], d[:, rest], m).max(-1)
        R = {"%s %d" % (k, n): v[n][k] for v in (small, o) for n in v if isinstance(n, int) for k in KEYS}; R.update({"added": o["look"], "added, no additional patient": o["look_b"], "added, with unrated": o["look_u"]})
        for k, a in R.items():
            t = [np.stack([a & (M >= 1 - 1e-9), a, (M >= 1 - 1e-9) * np.ones_like(a), a & (M < .8 - 1e-9), M < .8 - 1e-9]).astype(float) for M in (Mo, Mall)]; T[k] = T.get(k, 0) + np.stack(t)
        used = used + np.where(o["look"], np.array([*looks, top])[o["first"]], top)
    return T, used


def rates(t, w=None): t = t.sum(-1) if w is None else (t * w).sum(-1); return 100 * np.array([t[0] / max(t[2], 1e-9), t[1] and t[0] / t[1], t[3] / max(t[4], 1e-9)])


def total(p, name, reps, f=1., looks=LOOKS, sizes=(), home=None, gone=(), seed=0, jobs=6):
    R = p.map(go, [(name, seed * 100 + s, reps, f, looks, sizes, home, np.array(gone, int)) for s in range(jobs)], chunksize=1); return {k: sum(r[0][k] for r in R) for k in R[0][0]}, sum(r[1] for r in R) / (reps * jobs)


def show(T, C, ci=None):
    print("  %-32s %-42s %-24s" % ("", "check on patients not used: wrong of the", "check on all patients")); print("  %-32s %s" % ("rule", "unacceptable | accepted | right acceptance"))
    for k in T: a, b = rates(T[k][0]), rates(T[k][1]); print("  %-32s " % k + " | ".join("%5.1f%s" % (a[j], "" if ci is None else " [%.1f, %.1f]" % (ci[k][0][j], ci[k][1][j])) for j in range(3)) + "    ||  %5.1f | %5.1f | %5.1f" % tuple(b))


def bycause(T, C, keys):
    for c in dict.fromkeys(C):
        for k in keys: a = rates(T[k][0][:, C == c]); print("  %-18s %-24s pairs %3d | %5.1f | %5.1f | %5.1f" % (c, k, (C == c).sum(), *a))


if __name__ == "__main__":
    np.seterr(all="ignore"); W, name, reps = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]); looks = tuple(map(int, sys.argv[4].split(","))) if len(sys.argv) > 4 else LOOKS; sizes = tuple(n for n in (10, 20) if n < looks[0]); A, X, h, d, c, C = load(name); t = time.time(); top = "added", "guard %d" % max(looks), "patients %d" % max(looks), "unrated %d" % max(looks), "added, with unrated"
    with Pool(W) as p:
        T, used = total(p, name, reps, looks=looks, sizes=sizes); full = {k: rates(v[0]) for k, v in T.items()}; blocks = np.array_split(np.random.default_rng(5).permutation(len(h)), 20); J = [total(p, name, max(reps // 4, 5), looks=looks, sizes=sizes, gone=b, seed=i + 1)[0] for i, b in enumerate(blocks)] if len(h) > 100 else []; ci = None
        if J: ci = {k: (lambda x, r: (np.clip(full[k] - 1.96 * x, 0, 100), np.clip(full[k] + 1.96 * x, 0, 100)))(np.sqrt(19 / 20 * np.nansum((np.array([rates(j[k][0]) for j in J]) - np.mean([rates(j[k][0]) for j in J], 0)) ** 2, 0)), 0) for k in T}
        M = comp(A, h, d, MAR).max(-1); print("# main result:", name, "| patients", len(h), "| pairs", len(M), "unacceptable", (M >= 1).sum(), "below 0.8", (M < .8).sum(), "| random divisions", 6 * reps); show(T, C, ci); print("  patients used with the looks when M < 0.8: %.0f" % used[M < .8].mean()); print("\n# by cause, check on patients not used"); bycause(T, C, top)
        near = (M >= 1) & (M < 1.3); print("\n# near the margin, M from 1 to 1.3 in all patients, %d pairs: accepted %%" % near.sum(), {k: round(100 * T[k][0][1][near].sum() / (6 * reps) / max(near.sum(), 1), 1) for k in top})
        for f in (.5, 2.): U, _ = total(p, name, reps // 2, f=f, looks=looks, seed=50); print("\n# margins x", f); show({k: U[k] for k in top}, C)
        for home in dict.fromkeys(c):
            n = int((c == home).sum())
            if len(dict.fromkeys(c)) < 2: break
            L_ = tuple(x for x in LOOKS if x <= n); U, _ = total(p, name, reps // 2, looks=L_, home=home, seed=60); print("\n# decided on", COUNTRY.get(home, home), n, "patients, looks", L_, "| checked on the other countries"); show({k: v for k, v in U.items() if k.startswith("added") or k.endswith(" %d" % L_[-1])}, C)
    np.savez(AF + "final/%s_decide.npz" % name, **{k.replace(" ", "_").replace(",", ""): v for k, v in T.items()}, used=used, M=M); print(round(time.time() - t), "s")
