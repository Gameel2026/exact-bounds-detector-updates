import sys, os, time; sys.dont_write_bytecode = True; R_ = "STUDY/"; sys.path[:0] = [R_ + "af/rule", R_ + "af/final"]
from run import *; import kernels as Q; from numba import njit; from multiprocessing import Pool; W_ = R_ + "paper/work/"


@njit(cache=False)
def left(y, o, w):
    R = Q.differences(y, o, w, False); s, e = Q.runs(o & w); k = 0
    for j in range(len(s)):
        full = True; hit = False
        for i in range(s[j], e[j]): full &= R[i] > 0; hit |= R[i] > 0 and y[i] > 0
        k += not full and not hit
    return k, Q.lowest(y, o, w, R)


@njit(cache=False)
def many(y, G, P):
    out = np.zeros((len(P), 2))
    for i in range(len(P)): out[i] = np.array(left(y, G[P[i, 0]], G[P[i, 1]]))
    return out


def one(q):
    n, y, O, P = q; V = list(O); at = {v: i for i, v in enumerate(V)}; M = np.stack([np.unpackbits(O[v])[:n].astype(np.int8) for v in V]); return many(np.unpackbits(y)[:n].astype(np.int8), M, np.array([(at[a], at[b]) for a, b in P]))


if __name__ == "__main__":
    t = time.time(); out = {}
    with Pool(6) as p:
        for name in ("all", "afdb"):
            G = np.load(RULE + "final/%s_grids.npz" % name, allow_pickle=True)["G"].item(); Z = np.load(RULE + "final/%s.npz" % name); P = [tuple(x[:2]) for x in Z["pairs"]]; R = p.map(one, [(G["n"][i], G["y"][i], G["O"][i], P) for i in range(len(G["n"]))], chunksize=2); N = G["at"].max() + 1; X = np.stack([sum(R[i] for i in np.flatnonzero(G["at"] == j)) for j in range(N)], 1); assert np.allclose(X[..., 1], Z["S"][0][:, :, 0, 0]); out[name] = X[..., 0]; out[name + "_K"] = Z["A"][..., 3]; out[name + "_low"] = X[..., 1]; out[name + "_Kp"] = np.maximum(Z["run"].max(-1), X[..., 1]); out[name + "_pairs"] = Z["pairs"]
    np.savez(W_ + "shared.npz", **out); print(round(time.time() - t), "s")
    for n in ("all", "afdb"): a, b, c = (out[n + "_K"] - out[n + "_low"]).sum(1), out[n].sum(1), (out[n + "_Kp"] - out[n + "_low"]).sum(1); print(n, "pairs", len(a), "true added", a.sum(), "shared left", b.sum(), "earlier definition", c.sum(), "| share by both", a.sum() / b.sum(), a.sum() / c.sum(), "quartiles", np.nanpercentile(a / np.maximum(b, 1), [0, 25, 50, 75, 100]).round(2))
