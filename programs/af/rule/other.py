import sys, os, pickle, glob; os.chdir("STUDY/audit"); sys.path[:0] = ["STUDY/audit"]; from common import *
key = lambda v: tuple(int(x) for x in v.split("."))
def read(S, C, base, seed=0):
    T = {}; CC = C; tot = 0; L = K = 0; seen = 0; Kt = 0; todo = []; full = 0
    for k, (y, o, w) in S.items():
        C = CC if np.isscalar(CC) else CC[k]; n = min(len(y), len(o), len(w)); y, o, w = ((x[:n] > 0).astype(np.int8) for x in (y, o, w)); use = base[k][:n] > 0 if base else np.ones(n, bool); y, o, w = y * use, o * use, w * use; m = n // C + 1; R = np.zeros(m, bool); R[np.flatnonzero(o != w) // C] = 1; s, e = runs(y); O, W, D = (np.r_[0, np.cumsum(x)] for x in (o, w, o != w)); a, b = O[e] > O[s], W[e] > W[s]; ch = np.flatnonzero(D[e] > D[s])
        for i in ch:
            l, r = s[i] // C, (e[i] - 1) // C; h = np.flatnonzero(R[l:r + 1])[0] + l; u = v = h
            while True:
                x, z = max(s[i], u * C), min(e[i], (v + 1) * C)
                if o[x:z].any() and w[x:z].any() or u <= l and v >= r: break
                u, v = max(l, u - 1), min(r, v + 1); R[u:v + 1] = 1
        L += int(a.sum()) - int(b.sum()); full += int((a | b).sum()); tot += int(np.ceil(use.sum() / C)); T[k] = (y, o, w, R, s, e, a | b); known = np.array([R[p // C:(q - 1) // C + 1].any() and (o | w)[p:q].any() and any(R[c] and (o | w)[max(p, c * C):min(q, (c + 1) * C)].any() for c in range(p // C, (q - 1) // C + 1)) for p, q in zip(s, e)], bool) if len(s) else np.zeros(0, bool); K += int(known.sum()); ro, rw = len(runs(o)[0]), len(runs(w)[0]); Kt += max(ro, rw); c, d = runs(o & w); todo += [(k, int(x) // C, C) for x in c if not R[x // C]]; seen += int(R.sum()); T[k] += (known,)
    first = seen; need = 25 * L; verdict = "accepted" if K > need else None
    if verdict is None and Kt <= need: verdict = "refused without confirming"
    if verdict is None:
        for j in np.random.default_rng(seed).permutation(len(todo)):
            k, c, C = todo[j]; y, o, w, R, s, e, t, known = T[k]
            if R[c]: continue
            R[c] = 1; seen += 1
            for i in np.flatnonzero(~known & (s < (c + 1) * C) & (e > c * C)):
                if (o | w)[max(s[i], c * C):min(e[i], (c + 1) * C)].any(): known[i] = 1; K += 1
            if K > need: verdict = "accepted"; break
        else: verdict = "refused after all shared output"
    return dict(L=L, K=full, loss=100 * L / max(full, 1), first=100 * first / tot, read=100 * seen / tot, verdict=verdict, same=(verdict == "accepted") == (full > need))
def show(nm, O, Y, C, base=None, V=None):
    V = V or list(O); W = [V[0]]
    for v in V[1:]:
        if any(not np.array_equal(O[W[-1]][k], O[v][k]) for k in O[v]): W.append(v)
    for a, b in zip(W, W[1:]): r = read({k: (Y[k], O[a][k], O[b][k]) for k in O[b] if k in O[a]}, C, base); Z.append((nm, r)); print("%-34s %-8s to %-8s net lost %4d of %5d (%5.1f%%) | read: differences %5.1f%%, in all %5.1f%% | %s%s" % (nm, a, b, r["L"], r["K"], r["loss"], r["first"], r["read"], r["verdict"], "" if r["same"] else " | NOT THE VERDICT OF THE FULL RATING"))
Z = []; H = 100
def m(E, n):
    z = np.zeros(n, np.int8)
    for a, b in E: z[max(0, int(round(a * H))):min(n, int(round(b * H)))] = 1
    return z
D = {}
for f in glob.glob("out/walk_*.pkl"): w, v = os.path.basename(f)[5:-4].rsplit("_", 1); D[w, v] = pickle.load(open(f, "rb"))
who = sorted(set.intersection(*[set(x) for x in D.values()])); G = {p: np.load("data/mobilise/small/%s.npz" % p) for p in who}; N = {p: len(G[p]["acc"]) for p in who}; Y = {p: m(G[p]["wb"], N[p]) for p in who}
for w, c in (("mobgap", "GsdIluz"), ("mobgap", "GsdIonescu"), ("mobgap", "GsdAdaptiveIonescu"), ("scikit-digital-health", "gait")):
    V = sorted([v for x, v in D if x == w and c in D[x, v][who[0]]], key=key); show("walking " + c, {v: {p: m(D[w, v][p][c], N[p]) for p in who} for v in V}, Y, 30 * H)
S = pickle.load(open("out/sleep_data.pkl", "rb"))["spindle"]; k0 = next(iter(S)); print({k: (np.shape(v) if not np.isscalar(v) else v) for k, v in S[k0].items()})
fs = {k: S[k].get("fs", 100) for k in S}; print("sampling rates", set(fs.values())); B = {}
for k in S:
    if S[k]["y1"] is None: continue
    z = np.zeros(len(S[k]["y1"]), np.int8); [z.__setitem__(slice(a, b), 1) for a, b in S[k]["segments"]]; B[k] = z
won = {v: {} for v in sorted({os.path.basename(f).split("_")[1] for f in glob.glob("out/won_*.pkl")}, key=key)}
for f in glob.glob("out/won_*.pkl"): won[os.path.basename(f).split("_")[1]].update(pickle.load(open(f, "rb")))
ya = {os.path.basename(f)[5:-4]: pickle.load(open(f, "rb")) for f in glob.glob("out/yasa_*.pkl")}; ya = {v: ya[v]["spindle"] for v in sorted(ya, key=key) if "spindle" in ya[v]}
for nm, O in (("spindles Wonambi", won), ("spindles YASA", ya)):
    K = [k for k in set.intersection(*[set(O[v]) for v in O]) if k in B]; print(nm, len(K), "recordings"); show(nm, {v: {k: np.asarray(O[v][k]) for k in K} for v in O}, {k: S[k]["y1"] for k in K}, {k: int(30 * fs[k]) for k in K}, B)
for q in ("walking", "spindles"): x = [r for n, r in Z if n.startswith(q)]; print(q, "steps", len(x), "verdict of the full rating", sum(r["same"] for r in x), "| part read, median %.0f%%, range %.0f to %.0f%%" % (np.median([r["read"] for r in x]), min(r["read"] for r in x), max(r["read"] for r in x)))
