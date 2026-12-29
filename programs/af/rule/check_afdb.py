import time; from detectors import *; from multiprocessing import Pool
def one(k):
    o = scores("afdb", k, (128, 64, 32), (12, 24)); E, h = truth("afdb", k, flutter=False, least=0.); R = {}
    for v, w in o.items(): m = w[:, :2].mean(1); y = np.zeros(len(w), bool); [y.__setitem__((m >= a) & (m < b), True) for a, b in E]; R[v] = (w[:, 2], y, w[:, 1] - w[:, 0])
    return R
if __name__ == "__main__":
    t = time.time(); T, n = templates(); np.savez(RULE + "tateno.npz", T=T, n=n); print("beats of atrial fibrillation in the 16 classes", n.astype(int).tolist())
    with Pool(4) as p: R = p.map(one, [k for k, s in records("afdb")], chunksize=1)
    THR = {}
    for v in R[0]:
        s, y, d = (np.concatenate([r[v][j] for r in R]) for j in range(3)); q = np.unique(np.quantile(s, np.linspace(0, 1, 2001))); se = np.array([(d * (y & (s > x))).sum() for x in q]) / (d * y).sum(); sp = np.array([(d * (~y & (s <= x))).sum() for x in q]) / (d * ~y).sum(); i = np.argmin((1 - se) ** 2 + (1 - sp) ** 2); THR[v] = q[i]; print("%-16s threshold %.4g sensitivity %.1f specificity %.1f" % (v, q[i], 100 * se[i], 100 * sp[i]), "| at 0.353: %.1f %.1f" % (100 * (d * (y & (s > .353))).sum() / (d * y).sum(), 100 * (d * (~y & (s <= .353))).sum() / (d * ~y).sum()) if v == "Zhou" else "| at P 0.01: %.1f %.1f" % (100 * (d * (y & (s > .01))).sum() / (d * y).sum(), 100 * (d * (~y & (s <= .01))).sum() / (d * ~y).sum()) if v[0] == "T" else "", flush=True)
    print(round(time.time() - t), "s")
