import numpy as np, sys; Q = np.load("STUDY/af/rule/final/first_run.npz"); at, H, M, Mall, P = (Q[k] for k in ("at", "H", "M", "Mall", "pairs")); ok = at >= 0; N = list(Q["methods"]); bad, good = M >= 1 - 1e-9, M < .8 - 1e-9; new = lambda v: v[0] != "v" and not v.startswith("ArNet"); a = np.array([new(x[0]) + new(x[1]) for x in P]); fam = lambda v: "tenhz" if v[0] == "v" else v.split(" ")[0]; c = P[:, 2]; upd = c != "replacement"
def rates(j, on): x, b, g = ok[:, j][:, on], bad[:, on], good[:, on]; return 100 * np.array([(x & b).sum() / b.sum() if b.sum() else np.nan, (x & b).sum() / max(x.sum(), 1), (x & g).sum() / g.sum() if g.sum() else np.nan])
def row(nm, on): print("%-34s n %3d unacceptable %3d below 0.8 %3d |" % (nm, on.sum(), (Mall[on] >= 1).sum(), (Mall[on] < .8).sum()), " | ".join("%s %5.1f %5.1f %5.1f" % (k, *rates(j, on)) for k, j in (("full", 0), ("inferred", 2), ("trusted", 1), ("rule", 5))))
print("wrong of unacceptable, wrong of accepted, right; 480 divisions"); S = {"earlier, all": a == 0, "new detectors alone": a == 2, "mixed": a == 1, "all": a >= 0}; [row(k, v) for k, v in S.items()]
for k in ("half the share", "double the share"): j = [i for i, n in enumerate(N) if k in n][0]; print(k, {n: rates(j, v).round(1).tolist() for n, v in S.items()})
print("no abandoning", {n: rates(6, v).round(1).tolist() for n, v in S.items()}); print("by kind")
for nm, q in (("earlier", a == 0), ("new", a == 2), ("mixed", a == 1), ("all", a >= 0)):
    for k in dict.fromkeys(c[q]): row(nm + ", " + k, q & (c == k))
row("all updates", upd); row("all replacements", ~upd); row("earlier updates", upd & (a == 0)); print("by distance, accepted %: full, inferred, trusted")
B = (0, .8, 1, 1.3, 1.6, 3, 1e9)
for nm, q in (("updates only, all", upd), ("earlier pairs", a == 0), ("new alone", a == 2), ("all", a >= 0)):
    for lo, hi in zip((-1e9, *B[1:-1]), B[1:]): m = (M[:, q] >= lo) & (M[:, q] < hi); w = (Mall[q] >= lo) & (Mall[q] < hi); print("  %-18s M %4.1f to %4.1f pairs %3d decisions %6d |" % (nm, max(lo, 0), min(hi, 99), w.sum(), m.sum()), " ".join("%5.1f" % (100 * ok[:, j][:, q][m].mean()) for j in (0, 2, 1)))
i = [k for k in range(len(P)) if P[k][0] == "v2.1" and P[k][1] == "v2.2"][0]; print("release v2.1 to v2.2: M", Mall[i], "accepted in", ok[:, 0, i].sum(), "of 480")
