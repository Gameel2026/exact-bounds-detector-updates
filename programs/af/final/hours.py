import sys, time; sys.path[:0] = ["STUDY/patients/time", "STUDY/af/final", "STUDY/af/test"]; from base import *; from rules import rising_, level, draws, proxy; from engine13 import Night; import pandas as pd; from multiprocessing import Pool
S = CLIP * CELL * SPEED / 60; C_ = {}


def group(name, a, b, ids):
    if name not in C_: C_[name] = np.load(AF + "final/%s_grids.npz" % name, allow_pickle=True)["G"].item(); C_[name + "s"] = np.load(AF + "final/%s.npz" % name)
    G, Z = C_[name], C_[name + "s"]; R = [(j, r) for j, i in enumerate(ids) for r in np.flatnonzero(G["at"] == i)]; un = lambda x, r: np.unpackbits(x)[:G["n"][r]].astype(np.int8); y = [un(G["y"][r], r) for j, r in R]; O = [[un(G["O"][r][v], r) for j, r in R] for v in (a, b)]; h = Z["h"][ids]; d = np.zeros(len(ids)); [d.__setitem__(j, d[j] + (x == 0).sum() * CELL / 3600) for (j, r), x in zip(R, O[0])]
    N = Night([dict(i=j, y=x) for (j, r), x in zip(R, y)], h, CELL, PER, PER, tuple(MAR), clip=CLIP, den=d); return N, N.flat(O[0]), N.flat(O[1]), N.flat(y), float(h.sum()), len(R)


def go(q):
    name, k, n, looks, seed = q; Z = np.load(AF + "final/%s.npz" % name); a, b, cause = Z["pairs"][k]; m = len(Z["h"]); perm = np.random.default_rng([31, k, seed]).permutation(m); out = dict(pair=k, old=a, new=b, cause=cause, n=n); t = time.time()
    def run(ids, lev, prior=None, unrated=None):
        N, r, o, y, h, rec = group(name, a, b, ids); g = np.random.default_rng([158, len(ids)]); N.C = draws(len(ids), 1000, g); N.lev = lev; N.extra = np.array([0, 0, 1 - MAR[0]]); pr = None
        if unrated is not None: z, zu = (proxy(Z["X"][k][i], Z["h"][i], MAR, SLOPES, True) for i in (ids, unrated)); rr = len(ids) / (len(ids) + len(unrated)); N.each = -(1 - rr) * N.C @ z + rr * draws(len(unrated), 1000, g) @ zu; N.each = N.each / np.array([N.own.sum(), N.own.sum(), 1.])
        if prior: pr = np.zeros(N.size, np.int8); R = [r_ for i in ids for r_ in np.flatnonzero(C_[name]["at"] == i)]; [pr.__setitem__(slice(c, c + w), prior[r_]) for (c, w), r_ in zip(N.where, R) if r_ in prior]
        w, rt = N.run(r, o, y, np.zeros(N.size, np.int8), second=True, want=True, prior=pr, readers=1, opening=10 / S, first=30 / S, growth=.1, plan=1., switch=(h * SPEED * 60 + rec * 10) / S); R = [r_ for i in ids for r_ in np.flatnonzero(C_[name]["at"] == i)]; seen = {r_: np.maximum(rt[c:c + w_], 0 if pr is None else pr[c:c + w_]) for (c, w_), r_ in zip(N.where, R)}; return w, h, rec, seen
    if looks:
        s = o = 0; prior = {}; same = True; whole = 0
        for i, v in enumerate(looks):
            w, h, rec, prior = run(perm[:v], level(rising_(tuple(looks))[i], v), prior); s += w["seen"]; o += w["opens"]; same &= w["verdict"] == w["full"]; whole = max(whole, w["whole"])
            if w["verdict"] == 1: break
        out.update(kind="added", used=v)
    else: w, h, rec, _ = run(perm[:n], level(.05, n), None, perm[max(n, min(150, m // 2)):] if seed else None); s, o, same, whole = w["seen"], w["opens"], w["verdict"] == w["full"], w["whole"]; out.update(kind="with unrated" if seed else "fixed", used=n)
    out.update(verdict=w["verdict"], same=bool(same), M=w["M"], hours=h, whole=whole, openings=o, seen_h=s * CLIP * CELL / 3600, seconds=time.time() - t); [out.update({"partial%d" % x: (s * S + o * x) / 3600, "full%d" % x: (h * SPEED * 60 + rec * x) / 3600}) for x in (0, 10, 20)]; return out


def table(d):
    for (kind, n), g in d.groupby(["kind", "n"]): r = lambda x, e=g: 100 * e["partial%d" % x].sum() / e["full%d" % x].sum(); q = 100 * g.partial10 / g.full10; q2 = 100 * g.partial20 / g.full20; print("%-13s n %3d cases %3d equal %3d | patients %.0f | expert hours full %.1f partial %.1f / %.1f / %.1f (0, 10, 20 s) | %% of full %.0f %.0f %.0f | median at 10 s %.0f, 20 s %.0f; largest %.0f, %.0f; above 100%%: %d | rated %.0f%% of the time | switched to full %d | s %.0f" % (kind, n, len(g), g.same.sum(), g.used.mean(), g.full10.mean(), g.partial0.mean(), g.partial10.mean(), g.partial20.mean(), r(0), r(10), r(20), q.median(), q2.median(), q.max(), q2.max(), (q2 > 100).sum(), 100 * g.seen_h.sum() / g.hours.sum(), g.whole.sum(), g.seconds.mean()))


if __name__ == "__main__":
    W, name, cases = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]); looks = tuple(map(int, sys.argv[4].split(","))) if len(sys.argv) > 4 else LOOKS; Z = np.load(AF + "final/%s.npz" % name); g = np.random.default_rng(31); K = np.sort(g.choice(len(Z["pairs"]), min(cases, len(Z["pairs"])), replace=False)); real = np.flatnonzero(Z["pairs"][:, 2] != "decision setting"); K = np.unique(np.r_[K, real]) if cases >= 60 else K; top = max(looks); J = [(name, int(k), top, looks, 0) for k in K] + [(name, int(k), n, None, 0) for n in (10, 20, *looks) if n <= top for k in K] + [(name, int(k), top, None, 1) for k in K]; t = time.time(); R = []
    with Pool(W) as p:
        for r in p.imap_unordered(go, J): R.append(r); len(R) % 30 == 0 and pd.DataFrame(R).to_csv(AF + "final/%s_hours.csv" % name, index=False)
    d = pd.DataFrame(R); d.to_csv(AF + "final/%s_hours.csv" % name, index=False); table(d); print("by cause, looks:")
    for c, e in d[d.kind == "added"].groupby("cause"): print("  ", c, len(e), "% of full at 0, 10, 20 s:", *[round(100 * e["partial%d" % x].sum() / e["full%d" % x].sum()) for x in (0, 10, 20)])
    for x in d[(d.kind == "added") & (d.cause == "release")].itertuples(): print("   %-5s to %-5s M %.2f verdict %d after %d patients | full %.1f h, partial %.1f / %.1f / %.1f h" % (x.old, x.new, x.M, x.verdict, x.used, x.full10, x.partial0, x.partial10, x.partial20))
    print(round(time.time() - t), "s")
