import json; from detectors import *; from multiprocessing import Pool
def one(k): o = scores("afdb", k, (128, 64, 32)); E, h = truth("afdb", k, flutter=False, least=0.); m = {v: w[:, :2].mean(1) for v, w in o.items()}; return {v: (w[:, 2], np.array([any(a <= x < b for a, b in E) for x in m[v]]), w[:, 1] - w[:, 0]) for v, w in o.items()}
if __name__ == "__main__":
    with Pool(5) as p: R = p.map(one, [k for k, s in records("afdb")], chunksize=1)
    X = {}
    for v in R[0]:
        s, y, d = (np.concatenate([r[v][j] for r in R]) for j in range(3)); q = np.unique(np.quantile(s, np.linspace(0, 1, 2001))); se = np.array([(d * (y & (s > x))).sum() for x in q]) / (d * y).sum(); sp = np.array([(d * (~y & (s <= x))).sum() for x in q]) / (d * ~y).sum(); i = np.argmin((1 - se) ** 2 + (1 - sp) ** 2); f = np.array([(d * (s > x)).sum() for x in q]); X[v] = {"1": float(q[i]), **{"%.2f" % t: float(q[np.argmin(abs(f - t * f[i]))]) for t in (.8, .9, 1.1, 1.25)}}; print(v, X[v])
    json.dump(X, open(RULE + "thresholds.json", "w"), indent=1)
