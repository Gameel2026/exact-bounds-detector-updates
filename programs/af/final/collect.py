import sys, time, json, itertools; sys.path[:0] = ["STUDY/af/final", "STUDY/af/test", "STUDY/patients/order", "STUDY/patients"]; from base import *; from brute import one as count; from proxy_build import feats; from rules import comp; from multiprocessing import Pool
TEN = ["v1.1", "v2.0", "v2.1", "v2.2"]; REAL = TEN + ["ArNet2", "ArNetECG"]; SEEDS = ["v1.%d" % s for s in range(1, 7)]; NET = REAL[4:]
SETS = [(b, "gap %d" % g) for b in REAL for g in (90, 180, 300)] + [(b, "shortest %d" % g) for b in REAL for g in (90, 120, 180)] + [(b, "threshold %.2f" % t) for b in NET for t in (.2, .3, .4, .6, .7, .8)]
RESERVE = [(b, "gap %d" % g) for b in REAL for g in (120, 240, 600)] + [(b, "shortest %d" % g) for b in REAL for g in (60, 150, 240, 300)] + [(b, "threshold %.2f" % t) for b in NET for t in (.1, .35, .45, .55, .65, .9)]


def pairs(reserve=False):
    P = [(a, b, "release" if a in TEN and b in TEN else "replacement") for a, b in itertools.permutations(REAL, 2)] + [(a, b, "training again") for a, b in itertools.permutations(SEEDS, 2)]
    for b, s in SETS + (RESERVE if reserve else []): P += [(b, b + " " + s, "decision setting"), (b + " " + s, b, "decision setting")]
    return P


def version(db, k, v):
    b = v.split(" ")[0]; f = OUT(db, b, k); s = v[len(b) + 1:].split(" ")
    if not os.path.exists(f): return []
    w = np.load(f)["w"]; on = w[:, -1] > 0
    if s[0] == "threshold": on = w[:, 2] > float(s[1])
    E = [tuple(x) for x in w[on, :2]]; return merge(E, float(s[1])) if s[0] == "gap" else [e for e in merge(E, 1) if e[1] - e[0] >= float(s[1])] if s[0] == "shortest" else E


def record(q):
    db, k, P, least, flutter = q; E, h = truth(db, k, least=least, flutter=flutter); n = int(h / CELL); y = grid(E, n); V = sorted({v for p in P for v in p[:2]}); G = {v: grid(version(db, k, v), n) for v in V}; A, X, d = [], [], []
    for a, b, c in P: A.append(count(G[a], G[b], y, PER, PER)); X.append(feats(G[a], G[b])); d.append((G[a] == 0).sum() * CELL / 3600)
    alone = {v: [*count(np.zeros(n, np.int8), G[v], y, PER, PER)] for v in REAL + SEEDS[1:]}; return (np.array(A, float), np.array(X, float), np.array(d), h / 3600, y.mean(), alone, int((np.diff(np.r_[0, y]) == 1).sum())), ({v: np.packbits(G[v]) for v in V}, np.packbits(y), n)


if __name__ == "__main__":
    W, name, least, reserve = int(sys.argv[1]), sys.argv[2], float(sys.argv[3]), int(sys.argv[4]); flutter = "noflutter" not in name; dbs = sys.argv[5:]; P = pairs(reserve); J = [(db, k, s) for db in dbs for k, s in records(db)]; t = time.time()
    with Pool(W) as p: R = p.map(record, [(db, k, P, least, flutter) for db, k, s in J], chunksize=1)
    who = list(dict.fromkeys((db, s) for db, k, s in J)); at = np.array([who.index((db, s)) for db, k, s in J]); add = lambda q: np.stack([sum(q[i] for i in np.flatnonzero(at == j)) for j in range(len(who))], 1)
    A, X, d = add([r[0][0] for r in R]), add([r[0][1] for r in R]), add([r[0][2] for r in R]); A[..., 0] *= CELL / 60; X[..., 0] *= CELL / 60; h = np.array([sum(R[i][0][3] for i in np.flatnonzero(at == j)) for j in range(len(who))]); ev = np.array([sum(R[i][0][6] for i in np.flatnonzero(at == j)) for j in range(len(who))]); keep = np.flatnonzero((A != 0)[..., :3].any((1, 2)) | (X[..., :2] != 0).any((1, 2)))
    seen, K = {}, []
    for i in keep:
        q = P[i]; g = lambda v: b"".join(r[1][0][v].tobytes() for r in R); u = (hash(g(q[0])), hash(g(q[1])))
        if u[0] != u[1] and u not in seen: seen[u] = i; K.append(i)
    f = AF + "final/" + name; np.savez(f + ".npz", A=A[K], X=X[K], d=d[K], h=h, events=ev, pairs=np.array([P[i] for i in K]), who=np.array(who), dropped=np.array([P[i] for i in range(len(P)) if i not in K]))
    np.savez_compressed(f + "_grids.npz", G=np.array(dict(rec=J, at=at, y=[r[1][1] for r in R], n=[r[1][2] for r in R], O=[r[1][0] for r in R], h=[r[0][3] for r in R]), dtype=object))
    B = {v: np.sum([r[0][5][v] for r in R], 0) for v in REAL + SEEDS[1:]}; H = sum((1 - r[0][4]) * r[0][3] for r in R); json.dump(dict(alone={v: dict(found=100 * float(-b[2]) / ev.sum(), false_events_h=float(b[1]) / H, false_min_h=float(b[0]) * CELL / 60 / H) for v, b in B.items()}), open(f + "_alone.json", "w"), indent=1)
    print(name, "recordings", len(J), "patients", len(who), "hours", round(h.sum()), "episodes", ev.sum(), "pairs", len(K), "left out as equal", len(P) - len(K), round(time.time() - t), "s"); [print("  %-10s episodes found %5.1f%% | false episodes per h outside AF %.3f | false min per h %.3f" % (v, *x.values())) for v, x in json.load(open(f + "_alone.json"))["alone"].items()]
