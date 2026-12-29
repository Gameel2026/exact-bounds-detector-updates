import time, json; from detectors import *; sys.path[:0] = [AF + "test"]; from rules import comp, score as points, level, rising_, draws; import kernels as Q; from multiprocessing import Pool
RHO = .124; M0 = MAR[0]; LV = np.array([level(a, n) for a, n in zip(rising_(LOOKS), LOOKS)]); LK = np.array(LOOKS); SP = SPEED / 60; Z_ = {}
FAMILY = lambda v: "tenhz" if v[0] == "v" else v.split(" ")[0]; METHODS = ("full rating", "rule, abandoning", "rule, no abandoning", "rule, abandoning at half the count", "rule, events followed to both ends", "shared output trusted", "shared output inferred", "shared output inferred, half the share", "shared output inferred, double the share")


def load(name):
    if name in Z_: return Z_[name]
    Z = dict(np.load(RULE + "final/%s.npz" % ("all" if name == "all" else "old")))
    if name == "old": F = np.load(AF + "final/final_reserve.npz"); Z.update({k: F[k] for k in ("A", "X", "d", "h", "pairs", "who")}); Z["rec"] = np.bincount(np.load(AF + "final/final_reserve_grids.npz", allow_pickle=True)["G"].item()["at"])
    q = json.load(open(RULE + "share.json")); Z["p"] = np.array([q["%s > %s" % tuple(x[:2])] for x in Z["pairs"]]); Z["low"] = Z["S"][0][:, :, 0, 0].astype(float); Z["Kp"] = np.maximum(Z["run"].max(-1), Z["low"]); Z["Kp1"] = np.maximum(Z["run"].max(-1), Z["S"][1][:, :, 0, 0]); Z["S"] = Z["S"].astype(float); Z_[name] = Z; return Z


def decide(Z, p, Ds, which, ids=None):
    A, h, d = Z["A"], Z["h"], Z["d"]; I = np.arange(len(A)) if ids is None else ids; q = p[:LK[-1]]; a, dd = A[I][:, q], d[I][:, q]; S = points(a, h[q], dd, MAR)[..., :2]; ok = np.stack([(comp(a[:, :n], h[q[:n]], dd[:, :n], MAR)[..., 1:].max(-1) < .8 - 1e-9) & (np.max([((Ds[l] @ S[:, :n, j].T.astype(np.float32)) >= -1e-9).mean(0) for j in (0, 1)], 0) <= LV[l]) for l, n in enumerate(LOOKS)], 1); at = np.full((len(which), len(I)), -1); H = np.zeros((len(which), len(I), 4)); AH = np.zeros((len(I), 3))
    for r, i in enumerate(I):
        L, K = a[r, :, 2], a[r, :, 3]; low, kp = Z["low"][i, q], Z["Kp"][i, q]
        for m, k in enumerate(which):
            if k in (1, 2, 3, 4):
                e = int(k == 4); at[m, r], n, H[m, r, :3], f = Q.rule(L, K, Z["Kp1"][i, q] if e else kp, Z["S"][e][i, q], ok[r], Ds, LK, LV, M0, RHO, {1: 1., 2: 0., 3: 2., 4: 1.}[k]); AH[r] = f if k == 1 else AH[r]
            else:
                x = K if k == 0 else kp if k == 5 else low + min(1., Z["p"][i] * {6: 1., 7: .5, 8: 2.}[k]) * (kp - low); at[m, r] = Q.counted(L, x, ok[r], Ds, LK, LV, M0, RHO); n = LK[at[m, r]]; H[m, r, :3] = (h[q[:n]].sum() * 360, Z["rec"][q[:n]].sum(), 0) if k == 0 else Z["S"][0][i, q[:n], 0, 1:].sum(0)
            H[m, r, 3] = n
    return at, H, AH


hours = lambda H, x, border=0: ((H[..., 0] + border * H[..., 2]) * CELL * SP / 60 + H[..., 1] * x) / 3600 if False else (H[..., 0] + border * H[..., 2]) * CELL / 3600 * SP + H[..., 1] * x / 3600


def main(q):
    name, s = q; Z = load(name); g = np.random.default_rng([2027, 12, s]); p = g.permutation(len(Z["h"])); Ds = tuple(draws(n, 1000, g).astype(np.float32) for n in LOOKS); at, H, AH = decide(Z, p, Ds, range(9)); r = p[150:]; return at.astype(np.int8), H, AH, comp(Z["A"][:, r], Z["h"][r], Z["d"][:, r], MAR).max(-1)


def sets(P): new = lambda v: v[0] != "v" and not v.startswith("ArNet"); a = np.array([new(x[0]) + new(x[1]) for x in P]); return {"new detectors alone": a == 2, "old pairs": a == 0, "new against old": a == 1, "all together": a >= 0}


def boot(q):
    name, s, b = q; Z = load(name); P = Z["pairs"]; g = np.random.default_rng([2027, 13, s]); n = len(Z["h"]); FA = np.array([[FAMILY(v) for v in x[:2]] for x in P]); U = np.unique(FA); W = sets(P); m = np.bincount(g.integers(0, n, n), minlength=n) if b else np.ones(n, int); R = {}
    w = {}
    for k, on in W.items(): u_ = np.unique(FA[on]) if on.any() else U; c = np.bincount(g.integers(0, len(u_), len(u_)), minlength=len(u_)) if b else np.ones(len(u_), int); t = dict(zip(u_, c)); w[k] = np.array([0 if not o else t[x[0]] if x[0] == x[1] else t[x[0]] * t[x[1]] for x, o in zip(FA, on)], float)
    for _ in range(4):
        p = g.permutation(np.flatnonzero(m)); p = np.repeat(p, m[p]); Ds = tuple(draws(k, 1000, g).astype(np.float32) for k in LOOKS); at, H, AH = decide(Z, p, Ds, (0, 1, 5, 6)); r = p[150:]; r = r[~np.isin(r, p[:150])]; M = comp(Z["A"][:, r], Z["h"][r], Z["d"][:, r], MAR).max(-1); bad, good = M >= 1 - 1e-9, M < .8 - 1e-9; a = at >= 0
        for k, x in w.items(): R[k] = R.get(k, 0) + np.array([[x @ (y & bad), x @ y, x @ bad, x @ (y & good), x @ good] for y in a])
    return R


def share(t): return 100 * np.stack([t[..., 0] / np.maximum(t[..., 2], 1e-9), t[..., 0] / np.maximum(t[..., 1], 1e-9), t[..., 3] / np.maximum(t[..., 4], 1e-9)], -1)


if __name__ == "__main__":
    np.seterr(all="ignore"); W, name, reps, B = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); t0 = time.time(); Z = load(name); P = Z["pairs"]; Mall = comp(Z["A"], Z["h"], Z["d"], MAR).max(-1)
    with Pool(W) as p:
        R = p.map(main, [(name, s) for s in range(reps)], chunksize=1); t1 = time.time(); Bo = p.map(boot, [(name, s, True) for s in range(B)], chunksize=2) if B else []
    at, H, AH, M = (np.stack([r[j] for r in R]) for j in range(4)); np.savez_compressed(RULE + "final/%s_run.npz" % name, at=at, H=H.astype(np.float32), AH=AH.astype(np.float32), M=M, Mall=Mall, methods=METHODS)
    ok = at >= 0; bad, good = M >= 1 - 1e-9, M < .8 - 1e-9; print("divisions", reps, "| seconds", round(t1 - t0), round(time.time() - t1))
    for k, on in sets(P).items():
        if not on.any(): continue
        m = Mall[on]; print("\n## %s: pairs %d, unacceptable %d, below 0.8 %d, between 0.8 and 1 %d, near the margin (1 to 1.3) %d, (0.8 to 1.6) %d" % (k, on.sum(), (m >= 1).sum(), (m < .8).sum(), ((m >= .8) & (m < 1)).sum(), ((m >= 1) & (m < 1.3)).sum(), ((m >= .8) & (m < 1.6)).sum())); full = hours(H[:, 0][:, on], 10).mean()
        for j, v in enumerate(METHODS):
            a = ok[:, j][:, on]; b, g = bad[:, on], good[:, on]; T = np.array([(a & b).sum(), a.sum(), b.sum(), (a & g).sum(), g.sum()], float); e = H[:, j][:, on]; x = hours(e, 10); print("%-42s wrong %4.1f of unacceptable, %4.1f of accepted | right %5.1f | hours at 0, 10, 20 s %6.1f %6.1f %6.1f | %3.0f%% of full | median %5.1f, 95th %6.1f | accepted beyond the full rating %d, refused %d of %d" % (v, *share(T), *(hours(e, y).mean() for y in (0, 10, 20)), 100 * x.mean() / full, np.median(x), np.percentile(x, 95), (a & ~ok[:, 0][:, on]).sum(), (~a & ok[:, 0][:, on]).sum(), a.size))
        x = H[:, 1][:, on]; print("%-42s hours %.1f; with the extra cells at clip borders %.1f in place of %.1f; nothing beyond the differences in %.0f%% of the cases" % ("differences only, all patients seen", hours(AH[:, on], 10).mean(), hours(x, 10, 1).mean(), hours(x, 10).mean(), 100 * (abs(x[..., 0] - AH[:, on][..., 0]) < .5).mean()))
        for lo, hi in ((0, .8), (.8, 1), (1, 1.3), (1.3, 1.6), (1.6, 1e9)): q = (M[:, on] >= lo) & (M[:, on] < hi); q.any() and print("   M %.1f to %-4s cases %6d accepted %% " % (lo, "%.1f" % hi if hi < 9 else "", q.sum()) + " ".join("%s %.1f |" % (METHODS[j], 100 * ok[:, j][:, on][q].mean()) for j in (0, 1, 5, 6)))
        if B:
            z = np.array([share(r[k]) for r in Bo])
            for j, v in enumerate(("full rating", "rule, abandoning", "shared output trusted", "shared output inferred")): print("   interval, patients and families: %-24s" % v, " | ".join("%s [%.1f, %.1f]" % (c, *np.nanpercentile(z[:, j, i], [2.5, 97.5])) for i, c in enumerate(("of unacceptable", "of accepted", "right"))))
            x = z[:, 1] - z[:, 0]; print("   rule less full rating, right acceptances [%.1f, %.1f]" % tuple(np.nanpercentile(x[:, 2], [2.5, 97.5])))
        for c in dict.fromkeys(P[on][:, 2]): q = on & (P[:, 2] == c); print("   %-17s pairs %3d hours full %.0f, rule %.1f, without abandoning %.1f, differences %.1f" % (c, q.sum(), hours(H[:, 0][:, q], 10).mean(), hours(H[:, 1][:, q], 10).mean(), hours(H[:, 2][:, q], 10).mean(), hours(H[:, 5][:, q], 10).mean()))
