import sys, os, time; sys.dont_write_bytecode = True; R_ = "STUDY/"; sys.path[:0] = [R_ + "af/rule", R_ + "patients/time", R_ + "af/final"]
import run as RN; from run import *; import kernels as Q, pandas as pd; from engine13 import Night; from rules import rising_, level, draws; from multiprocessing import Pool
S = CLIP * CELL * SPEED / 60; G_ = {}; W_ = "STUDY/paper/work/"; Y_ = np.load(W_ + "shared.npz"); a_, b_ = (Y_["afdb_K"] - Y_["afdb_low"]).sum(1), Y_["afdb"].sum(1); SH = {tuple(x[:2]): a_[i] / b_[i] if b_[i] > 0 else a_.sum() / b_.sum() for i, x in enumerate(Y_["afdb_pairs"])}


def grids(name):
    if name not in G_: G_[name] = np.load(RULE + "final/all_grids.npz" if name == "all" else AF + "final/final_reserve_grids.npz", allow_pickle=True)["G"].item()
    return G_[name]


def spans(x): e = np.diff(np.r_[0, x.astype(int), 0]); return np.flatnonzero(e == 1), np.flatnonzero(e == -1)


def direct(Z, k, p, Kx):
    q = p[:150]; A, h, d = Z["A"][k][q], Z["h"][q], Z["d"][k][q]; Ds = [draws(n, 1000, np.random.default_rng([158, n])).astype(np.float32) for n in LOOKS]; X = points(A[None], h, d[None], MAR)[..., :2]; ok = np.array([(comp(A[None, :n], h[:n], d[None, :n], MAR)[0, 1:].max() < .8 - 1e-9) and max(((Ds[l] @ X[0, :n, j].astype(np.float32)) >= -1e-9).mean() for j in (0, 1)) <= LV[l] for l, n in enumerate(LOOKS)]); return int(Q.counted(A[:, 2], Kx[q], ok, tuple(Ds), LK, LV, M0, RHO))


def one(q):
    name, k, form = q; Z = load(name); G = grids(name); a, b, cause = Z["pairs"][k]; h, d = Z["h"], Z["d"][k]; perm = np.random.default_rng([31, k, 0]).permutation(329); t = time.time(); share = {"exact": 0., "trusted": 1., "inferred": SH[a, b]}[form]; un = lambda x, r: np.unpackbits(x)[:G["n"][r]].astype(np.int8); data = {}; carry = .5; Ks = 0.; Kx = Z["A"][k, :, 3].copy(); Kc = np.zeros(329)
    for i in perm[:150]:
        L = []; extra = 0
        for r in np.flatnonzero(G["at"] == i):
            y, o, w = un(G["y"][r], r), un(G["O"][r][a], r), un(G["O"][r][b], r)
            if form == "exact": L.append([r, y, o, w, None, 0]); continue
            D = Q.differences(y, o, w, False).astype(bool); z = np.where(D, y, 0).astype(np.int8); gaps = [(u, v) for u, v in zip(*spans(~D)) if u and v < len(z) and z[u - 1] and z[v]]; [z.__setitem__(slice(u, v), 1) for u, v in gaps]; s, e = spans((o > 0) & (w > 0)); q0 = [(u, v) for u, v in zip(s, e) if not (z[u:v] & D[u:v]).any() and not D[u:v].all()]; extra += len(q0); q0 = [(u, v) for u, v in q0 if not z[u:v].any()]; L.append([r, z, o, w, D, q0])
        if form != "exact":
            c = [(j, u, v) for j, x in enumerate(L) for u, v in x[5]]; Kx[i] = Z["low"][k, i] + share * extra; want = share * extra; m = int(np.floor(want + carry)); carry += want - m; T = []
            for j, u, v in c: D, z = L[j][4], L[j][1]; f = np.flatnonzero(~D[u:v] & (z[u:v] == 0)) + u; f = f[(f == 0) | ~(z[np.maximum(f - 1, 0)] > 0)]; f = f[(f == len(z) - 1) | ~(z[np.minimum(f + 1, len(z) - 1)] > 0)]; T.append([(j, x) for x in f[:: 2]] if len(f) < 3 or (np.diff(f) == 1).all() else [(j, x) for x in f if (x - f[0]) % 2 == 0])
            one_ = [x[0] for x in T if x]; more = [y_ for x in T for y_ in x[1:]]; ev = lambda x, n_: [x[g_] for g_ in np.floor((np.arange(n_) + .5) * len(x) / n_).astype(int)] if n_ else []; p1 = ev(one_, min(m, len(one_))); p2 = ev(more, min(max(m - len(one_), 0), len(more))); Ks += m - len(p1) - len(p2)
            for j, x in p1 + p2: L[j][1][x] = 1
            Kc[i] = sum(Q.parts(x[1], x[2], x[3])[3] for x in L)
        data[i] = L
    out = dict(group=name, pair=k, old=a, new=b, cause=cause, form=form); seen = opens = 0; prior = {}; same = True
    for l, n in enumerate(LOOKS):
        ids = perm[:n]; P = [(j, x) for j, i in enumerate(ids) for x in data[i]]; N = Night([dict(i=j, y=x[1]) for j, x in P], h[ids], CELL, PER, PER, tuple(MAR), clip=CLIP, den=d[ids]); g = np.random.default_rng([158, n]); N.C = draws(n, 1000, g); N.lev = level(rising_(tuple(LOOKS))[l], n); N.extra = np.array([0, 0, 1 - MAR[0]]); pr = np.zeros(N.size, np.int8)
        for (c, w_), (j, x) in zip(N.where, P):
            if x[4] is not None: pr[c:c + w_] = ~x[4]
            if x[0] in prior: pr[c:c + w_] = np.maximum(pr[c:c + w_], prior[x[0]])
        full = (h[ids].sum() * SPEED * 60 + len(P) * 10) / S; w, rt = N.run(N.flat([x[2] for j, x in P]), N.flat([x[3] for j, x in P]), N.flat([x[1] for j, x in P]), np.zeros(N.size, np.int8), second=True, want=True, prior=pr if pr.any() else None, readers=1, opening=10 / S, first=30 / S, growth=.1, plan=1., switch=full if form == "exact" else 0.); prior = {x[0]: np.maximum(rt[c:c + w_], pr[c:c + w_]) for (c, w_), (j, x) in zip(N.where, P)}; seen += w["seen"]; opens += w["opens"]; same &= w["verdict"] == w["full"]
        if w["verdict"] == 1: break
    rest = sum(((p == 0) & (x[4] if x[4] is not None else True)).sum() for j, x in P for p in [prior[x[0]]]); out.update(used=n, verdict=w["verdict"], same=bool(same), M=w["M"], short=Ks, target=Kx[perm[:150]].sum(), built=Kc[perm[:150]].sum(), direct=direct(Z, k, perm, Kx), unread=int(rest), **{"h%d" % x: (seen * S + opens * x) / 3600 for x in (0, 10, 20)}, full10=(h[ids].sum() * SPEED * 60 + len(P) * 10) / 3600, seconds=time.time() - t); return out


if __name__ == "__main__":
    np.seterr(all="ignore"); W = int(sys.argv[1]); D = pd.read_csv(RULE + "final/exact_all.csv"); J = [("old" if g == "old" else "all", int(k), f) for g, k in zip(D.group, D.pair) for f in ("inferred", "trusted")]; lim = float(sys.argv[2]); t = time.time()
    if len(sys.argv) > 3 and sys.argv[3] == "check": J = [("all", 319, "trusted"), ("all", 319, "inferred"), ("all", 273, "trusted"), ("old", 28, "trusted"), ("all", 446, "inferred"), ("all", 500, "trusted")]
    elif len(sys.argv) > 3: g = np.random.default_rng(0); J = [J[i] for i in g.choice(len(J), int(sys.argv[3]), replace=False)]; J += [(a, b, "exact") for a, b, c in J[:4]]
    f = W_ + ("forms_try.csv" if len(sys.argv) > 3 else "forms.csv"); R = []; g = np.random.default_rng(1); J = [J[i] for i in g.permutation(len(J))]
    with Pool(W) as p:
        for r in p.imap_unordered(one, J):
            R.append(r); len(R) % 20 == 0 and pd.DataFrame(R).to_csv(f, index=False)
            if time.time() - t > lim: print("stopped at", len(R), "of", len(J)); p.terminate(); break
    pd.DataFrame(R).to_csv(f, index=False); print(len(R), "of", len(J), round(time.time() - t), "s")
