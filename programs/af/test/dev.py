import sys; sys.path.insert(0, "STUDY/af/test"); from rules import *; from multiprocessing import Pool; import collections, time
def data(nm):
    if nm == "freezing":
        from cohort import load; A, h, _ = load(); A = A.astype(float); return A, h, np.tile(h, (len(A), 1)), np.array([.05, 2., 240.]), np.load(ROOT + "patients/proxy_freezing.npz")["X"]
    if nm == "neonates": Z = np.load(ROOT + "patients/neonates/pairs.npz"); A = Z["A"].astype(float); h = Z["h"]; X = np.load(ROOT + "patients/proxy_neonates.npz")["X"].copy(); A[..., 0] /= 60; X[..., 0] /= 60; return A, h, np.tile(h, (len(A), 1)), np.array([.05, .36, 1.3]), X
    Z = np.load(ROOT + "af/pilot/scores.npz"); return Z["A"], Z["h"], Z["d"], np.array([.05, 1 / 24, .25]), Z["X"]
def job(q):
    nm, seed, reps, looks, N, false = q; A, h, d, m, X = data(nm); k = len(h); g = np.random.default_rng([7, seed]); R = collections.defaultdict(float)
    for _ in range(reps):
        o = tests(A, X, h, d, m, g.integers(0, k, max(looks)), g.integers(0, k, N), g, looks, D=600, false=false, **(dict(slopes=(0., .1, .5), only=True) if nm == 'pilot' else {}))
        for a, b in o.items():
            if a == "first": R["first"] = R["first"] + np.minimum(b, len(looks) - 1)
            elif isinstance(b, dict): [R.__setitem__((a, c), R[a, c] + v) for c, v in b.items()]
            else: R[a] = R[a] + b
    return {a: v / reps for a, v in R.items()}
if __name__ == "__main__":
    np.seterr(all="ignore"); t = time.time(); reps = int(sys.argv[2])
    with Pool(int(sys.argv[1])) as p:
        for nm in sys.argv[3].split(","):
            A, h, d, m, X = data(nm); M = comp(A, h, d, m).max(-1); bad, good = M >= 1 - 1e-9, M < .8 - 1e-9; near = bad & (M < 1.3); print("\n#", nm, "patients", len(h), "pairs", len(M), "unacceptable", bad.sum(), "below .8", good.sum(), flush=True)
            for looks in [tuple(map(int, l.split(","))) for l in sys.argv[4].split(";")]:
                for false in map(float, sys.argv[5].split(",")):
                    R = p.map(job, [(nm, s, reps, looks, int(sys.argv[6]), false) for s in range(6)]); H = {a: np.mean([r[a] for r in R], 0) for a in R[0]}; f = lambda a: "%5.1f %5.1f %5.1f near %4.1f" % (*shares(H[a], bad, good), 100 * H[a][near].mean() if near.any() else 0)
                    print(" looks", looks, "levels", rising_(looks).round(4), "additional false event", false)
                    for n in looks: print("   n %3d guard %s | patients %s | without additional %s | with %s unrated %s" % (n, f((n, "guard")), f((n, "patients")), f((n, "bare")), sys.argv[6], f((n, "unrated"))))
                    print("   added groups:", f("look"), "| without additional", f("look_b"), "| with unrated", f("look_u"), "| largest one pair %.1f" % (100 * H["look"][bad].max()), flush=True)
    print(round(time.time() - t), "s")
