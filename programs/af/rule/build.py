import time, itertools, hashlib; from detectors import *; import kernels as Q; from multiprocessing import Pool; sys.path[:0] = [AF + "test"]
OLD = ["v1.1", "v2.0", "v2.1", "v2.2", "ArNet2", "ArNetECG"]; GAPS = (90, 120, 180, 240, 300, 600); SHORT = (60, 90, 120, 150, 180, 240, 300); TIMES = (.8, .9, 1.1, 1.25); WINDOWS = ("Lian 64", "Lian 32")
OLDEST = OLD + ["v1.%d" % i for i in range(1, 7)]; P0 = [tuple(p) for p in np.load(AF + "final/final_reserve.npz")["pairs"]]
SET = lambda b: ["%s | gap %d" % (b, g) for g in GAPS] + ["%s | shortest %d" % (b, g) for g in SHORT] + ["%s | time %.2f" % (b, t) for t in TIMES]


def pairs():
    P = [(a, b, "replacement") for a, b in itertools.permutations(NEW, 2)] + [(a, b, "window length") for a, b in itertools.permutations(("Lian", *WINDOWS), 2)]
    for b in NEW:
        for v in SET(b): P += [(b, v, "decision setting"), (v, b, "decision setting")]
    return P, [q for a in NEW for b in OLD for q in ((a, b, "replacement"), (b, a, "replacement"))]


def flagged(w, x):
    on = w[:, 2] > x; i = np.flatnonzero(on)
    if not len(i): return []
    cut = np.r_[True, (np.diff(i) > 1) | (w[i[1:], 0] - w[i[:-1], 1] > 3.)]; s = np.flatnonzero(cut); e = np.r_[s[1:], len(i)] - 1; return list(zip(w[i[s], 0], w[i[e], 1]))


def outputs(db, k, X):
    W = scores(db, k, (128, 64, 32)); G = {}
    for b in (*NEW, *WINDOWS):
        E = flagged(W[b], X[b]["1"]); G[b] = E
        if b in NEW: G.update({"%s | gap %d" % (b, g): merge(E, float(g)) for g in GAPS}); G.update({"%s | shortest %d" % (b, g): [e for e in merge(E, 1) if e[1] - e[0] >= g] for g in SHORT}); G.update({"%s | time %.2f" % (b, t): flagged(W[b], X[b]["%.2f" % t]) for t in TIMES})
    return G


def one(q):
    db, k, X, P, y, n, O = q
    if y is None: E, h = truth(db, k); n = int(h / CELL); y = grid(E, n); from collect import version; O = {v: np.packbits(grid(version(db, k, v), n)) for v in sorted({v for p in P for v in p[:2]}) if v.split(" ")[0] in OLDEST}
    else: y = np.unpackbits(y)[:n].astype(np.int8)
    G = {v: grid(e, n) for v, e in outputs(db, k, X).items()} if X else {}; G.update({v: np.unpackbits(b)[:n].astype(np.int8) for v, b in O.items()}); V = sorted({v for p in P for v in p[:2]}); at = {v: i for i, v in enumerate(V)}; I = np.array([(at[a], at[b]) for a, b, c in P]); M = np.stack([G[v] for v in V]); r = Q.record(y, M, I); g = np.random.default_rng([4, n]); t = [0, 0, 0, int((r[1][:, :, -1, 0] != r[0][:, 3]).sum())]
    for i in g.choice(len(P), 4, replace=False):
        for e in (False, True): z = Q.certain(y, M[I[i, 0]], M[I[i, 1]], Q.steps(y, M[I[i, 0]], M[I[i, 1]], e)[1], 5, int(g.integers(1 << 30))); t[0] += 5; t[1] += z[0]; t[2] += z[1]
    return r, {v: np.packbits(M[at[v]]) for v in V}, np.packbits(y), n, t


if __name__ == "__main__":
    np.seterr(all="ignore"); W, name = int(sys.argv[1]), sys.argv[2]; t = time.time(); import json; F = np.load(AF + "final/final_reserve_grids.npz", allow_pickle=True)["G"].item() if name != "afdb" else None; X = json.load(open(RULE + "thresholds.json")) if name != "old" else None
    if name == "afdb": J = [("afdb", k, s) for k, s in records("afdb")]; A_, B_ = pairs(); P = P0 + A_ + B_; T = [(db, k, X, P, None, 0, {}) for db, k, s in J]; at = np.arange(len(J)); h = np.array([truth(db, k)[1] / 3600 for db, k, s in J])
    else: J = F["rec"]; Z = np.load(AF + "final/final_reserve.npz"); A_, B_ = pairs() if name == "all" else ([], []); P = P0 + A_ + B_; T = [(db, k, X, P, F["y"][i], F["n"][i], F["O"][i]) for i, (db, k, s) in enumerate(J)]; at = np.array(F["at"]); h = Z["h"]
    with Pool(W) as p: R = p.map(one, T, chunksize=2)
    N = at.max() + 1; add = lambda f: np.stack([sum(f(R[i]) for i in np.flatnonzero(at == j)) for j in range(N)], 1); A = add(lambda r: r[0][0]); S = np.stack([add(lambda r: r[0][1][v]) for v in (0, 1)]); d = add(lambda r: r[0][2]) * CELL / 3600; A[..., 0] *= CELL / 60; H = lambda v: hashlib.sha1(b"".join(r[1][v].tobytes() for r in R)).digest(); fp = {v: H(v) for v in R[0][1]}; seen = set(); K = []
    for i, (a, b, c) in enumerate(P):
        u = (fp[a], fp[b])
        if name == "all" and (u[0] == u[1] or u in seen): continue
        seen.add(u); K.append(i)
    print(name, "recordings", len(J), "patients", N, "pairs", len(P), "kept", len(K), "| truths tried in the time not read", sum(r[4][0] for r in R), "numerators changed", sum(r[4][1] for r in R), "lowest count above the true one", sum(r[4][2] for r in R), "| exact count missed after all outputs were read", sum(r[4][3] for r in R), "|", round(time.time() - t), "s")
    if name == "old": print("counts equal to the frozen ones", np.allclose(A[..., :4], Z["A"]), "| time outside the old output", np.allclose(d, Z["d"]))
    else: np.savez(RULE + "final/%s.npz" % name, A=A[K][..., :4], X=np.zeros((len(K), N, 6)), run=A[K][..., 4:], S=S[:, K].astype(np.float32), d=d[K], h=h, rec=np.bincount(at), pairs=np.array([P[i] for i in K]), who=np.array([(J[np.flatnonzero(at == j)[0]][0], J[np.flatnonzero(at == j)[0]][2]) for j in range(N)])); np.savez_compressed(RULE + "final/%s_grids.npz" % name, G=np.array(dict(rec=J, at=at, y=[r[2] for r in R], n=[r[3] for r in R], O=[r[1] for r in R]), dtype=object))
    if name == "old": np.savez(RULE + "final/old.npz", S=S.astype(np.float32), run=A[..., 4:])
    if name == "afdb":
        k0, kt = S[0][:, :, 0, 0], np.maximum(A[..., 4:].max(-1), S[0][:, :, 0, 0]); a, b = (A[..., 3] - k0).sum(1), (kt - k0).sum(1); q = np.where(b > 0, a / np.maximum(b, 1), a.sum() / b.sum()); json.dump({"%s > %s" % p[:2]: float(x) for p, x in zip(P, q)}, open(RULE + "share.json", "w"), indent=0); print("share of the shared outputs that add an event, AFDB: all pairs %.3f, quartiles over pairs" % (a.sum() / b.sum()), np.percentile(q, [25, 50, 75]).round(3))
