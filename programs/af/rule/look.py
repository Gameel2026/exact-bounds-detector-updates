from run import *
Z = load("all"); P = Z["pairs"]; A, h, d = Z["A"], Z["h"], Z["d"]; s = sets(P); M = comp(A, h, d, MAR); R = np.load(RULE + "final/all_run.npz"); H = R["H"]; at = R["at"]; new = s["new detectors alone"]; un = M.max(-1) >= 1
print("new alone, unacceptable pairs: beyond the margin for lost events %d, false episodes %d, false time %d of %d; only lost %d" % (*[(M[new & un, j] >= 1).sum() for j in range(3)], (new & un).sum(), ((M[new & un, 0] >= 1) & (M[new & un, 1:].max(-1) < 1)).sum()))
x = hours(H, 10); full, ru, no = x[:, 0], x[:, 1], x[:, 2]
for nm, q in (("new alone", new), ("old", s["old pairs"]), ("all", s["all together"])):
    for lab, on in (("acceptable, M < 0.8", q & (M.max(-1) < .8)), ("0.8 to 1.6", q & (M.max(-1) >= .8) & (M.max(-1) < 1.6)), ("1.6 and more", q & (M.max(-1) >= 1.6))): print("%-10s %-20s pairs %3d full %5.1f rule %5.1f (%2.0f%%) without abandoning %5.1f differences %5.1f" % (nm, lab, on.sum(), full[:, on].mean(), ru[:, on].mean(), 100 * ru[:, on].mean() / full[:, on].mean(), no[:, on].mean(), hours(R["AH"][:, on], 10).mean()))
u, c = np.unique([FAMILY(v) for v in P[new][:, 0]], return_counts=True); print("hours of the rule by detector of the old version:", {k: (round(float(ru[:, new & np.array([FAMILY(v) == k for v in P[:, 0]])].mean()), 1), round(float(ru[:, new & np.array([FAMILY(v) == k for v in P[:, 0]])].mean() / full[:, new & np.array([FAMILY(v) == k for v in P[:, 0]])].mean() * 100))) for k in u})
print("acceptable new pairs:"); [print("  ", *P[i], M[i].round(2), "full accepts %.0f%% rule %.0f%% trusted %.0f%%" % tuple(100 * (at[:, j, i] >= 0).mean() for j in (0, 1, 5)), "hours %.1f of %.0f" % (ru[:, i].mean(), full[:, i].mean())) for i in np.flatnonzero(new & (M.max(-1) < 1))]
print("share of full time, division by division, new alone: %.1f to %.1f%%; divisions above 25%%: %d of 100" % (*np.percentile(100 * ru[:, new].mean(1) / full[:, new].mean(1), [2.5, 97.5]), (ru[:, new].mean(1) / full[:, new].mean(1) > .25).sum())); print("at 0 s of opening %.1f%%, 20 s %.1f%%" % tuple(100 * hours(H[:, 1][:, new], y).mean() / hours(H[:, 0][:, new], y).mean() for y in (0, 20)))
g = np.load(RULE + "final/all_grids.npz", allow_pickle=True)["G"].item(); V = [*NEW, "Lian 64", "Lian 32", "v2.2", "ArNet2", "ArNetECG"]; T = {v: np.zeros(6) for v in V}; hh = 0
for y, n, O in zip(g["y"], g["n"], g["O"]):
    y = np.unpackbits(y)[:n].astype(np.int8); hh += (y == 0).sum() / 360; z = np.zeros(n, np.int8)
    for v in V: T[v] += np.array(Q.parts(y, z, np.unpackbits(O[v])[:n].astype(np.int8)))
ev = sum(Q.runs(np.unpackbits(y)[:n].astype(np.int8))[0].size for y, n in zip(g["y"], g["n"]))
for v in V: print("  %-12s events found %5.1f%% | false episodes per h %.2f | false min per h %.2f" % (v, -100 * T[v][2] / ev, T[v][1] / hh, T[v][0] / 6 / hh))
