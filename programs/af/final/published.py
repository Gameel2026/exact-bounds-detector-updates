import sys, warnings; warnings.filterwarnings("ignore"); sys.path.insert(0, "STUDY/af/final"); from base import *; sys.path.insert(0, AF + "sources/tenhz-main"); from afpipe import data; from afpipe.competitors import window_labels
from concurrent.futures import ProcessPoolExecutor
def one(q):
    db, k = q; r = data.load_wfdb({**CFG[db], "resample_to": None}, k, folder(db, k)) if db != "iridia" else data.convert(CFG[db], k, folder(db, k)); r["sig_n"] = len(r["sig"]); fs = r["fs"]; a = {x: r[x] for x in r if x != "sig"}; a["n"] = r["sig_n"]; o = []
    for v in ("ArNet2", "ArNetECG", "v1.1", "v2.1", "v2.2"):
        W = np.load(OUT(db, v, k))["w"]; l = window_labels(a, np.rint(W[:, 0] * fs).astype(np.int64), np.rint(W[:, 1] * fs).astype(np.int64)); p = W[:, -1] > 0; u = l >= 0; y = l == 1; s = np.array([(p & y & u).sum(), (p & ~y & u).sum(), (~p & y & u).sum(), u.sum()]); n = int(len(r["sig"]) / fs / CELL); E = [e for e in truth(db, k)[0]]; g = grid(E, n); c = grid([tuple(e) for e in W[p, :2]], n); o.append(np.r_[s, (g & c).sum(), (c & (1 - g)).sum(), ((1 - c) & g).sum()])
    return k, np.array(o)
if __name__ == "__main__":
    for db in sys.argv[1:]:
        with ProcessPoolExecutor(4) as p: R = list(p.map(one, [(db, k) for k, s in records(db)]))
        S = sum(o for k, o in R); print(db, *["%s F1 on own windows %.2f of %d, on cells %.2f |" % (v, 200 * s[0] / (2 * s[0] + s[1] + s[2]), s[3], 200 * s[4] / (2 * s[4] + s[5] + s[6])) for v, s in zip(("ArNet2", "ArNetECG", "v1.1", "v2.1", "v2.2"), S)])
        for j, v in ((0, "ArNet2"), (1, "ArNetECG")): d = np.array([o[j, 5] + o[j, 6] for k, o in R]); i = np.argsort(-d)[:8]; print("  ", v, "recordings with most differing cells (false, missed):", [(R[x][0], int(R[x][1][j, 5]), int(R[x][1][j, 6])) for x in i], "all", d.sum())
