import sys, os, time; sys.dont_write_bytecode = True; R_ = "STUDY/"; sys.path[:0] = [R_ + "af/rule", R_ + "af/final"]
from run import *; import rules as RU, kernels as Q; from rules import tests; from multiprocessing import Pool; W_ = R_ + "paper/work/"
Y = np.load(W_ + "shared.npz"); a_, b_ = (Y["afdb_K"] - Y["afdb_low"]).sum(1), Y["afdb"].sum(1); PP = {tuple(x[:2]): i for i, x in enumerate(Y["afdb_pairs"])}
def share(P): i = np.array([PP[tuple(x[:2])] for x in P]); return np.where(b_[i] > 0, a_[i] / np.maximum(b_[i], 1), a_.sum() / b_.sum())
FORMS = ("trusted", "inferred", "inferred, at most one", "inferred, half", "inferred, double")
def ks(Z): q = share(Z["pairs"])[:, None]; low, c = Y["all_low"], Y["all"]; return np.stack([low + c, low + q * c, low + np.minimum(q, 1) * c, low + .5 * q * c, low + 2 * q * c])


def one(s):
    Z = load("all"); A, h, d = Z["A"], Z["h"], Z["d"]; X = np.load(AF + "final/final_reserve.npz")["X"]; old = sets(Z["pairs"])["old pairs"]; Ao, do = A[old], d[old]; g = np.random.default_rng([2027, s]); out = []; cap = []; orig = RU.draws; KX = np.concatenate([A[None, ..., 3], ks(Z)])
    def draw(n, D, g_): c = orig(n, D, g_); cap.append(c); return c
    RU.draws = draw
    for _ in range(80):
        p = g.permutation(np.arange(329)); cap.clear(); tests(Ao, X, h, do, MAR, p[:150], p[150:], g, LOOKS, slopes=SLOPES, only=True); Ds = tuple(cap[2 * i].astype(np.float32) for i in range(4)); tests(Ao, X, h, do, MAR, p[:150], p[150:], g, (10, 20), slopes=SLOPES, only=True)
        q = p[:150]; a, dd = A[:, q], d[:, q]; S = points(a, h[q], dd, MAR)[..., :2]; ok = np.stack([(comp(a[:, :n], h[q[:n]], dd[:, :n], MAR)[..., 1:].max(-1) < .8 - 1e-9) & (np.max([((Ds[l] @ S[:, :n, j].T.astype(np.float32)) >= -1e-9).mean(0) for j in (0, 1)], 0) <= LV[l]) for l, n in enumerate(LOOKS)], 1)
        out.append(np.array([[Q.counted(a[i, :, 2], K[i, q], ok[i], Ds, LK, LV, M0, RHO) for i in range(len(A))] for K in KX], np.int8))
    RU.draws = orig; return np.stack(out)


if __name__ == "__main__":
    np.seterr(all="ignore"); t = time.time()
    with Pool(6) as p: at = np.concatenate(p.map(one, range(6), chunksize=1))
    F = np.load(RULE + "final/first_run.npz"); print("full rating as stored", (at[:, 0] == F["at"][:, 0]).all(), round(time.time() - t), "s"); np.savez_compressed(W_ + "forms_decide.npz", at=at, forms=("full",) + FORMS); M, P = F["M"], F["pairs"]; bad, good = M >= 1 - 1e-9, M < .8 - 1e-9; s = sets(P)
    for k, on in s.items():
        for nm, v in [("full", at[:, 0]), ("earlier trusted", F["at"][:, 1]), ("earlier inferred", F["at"][:, 2])] + [(f, at[:, j + 1]) for j, f in enumerate(FORMS)]: x = v[:, on] >= 0; b, g = bad[:, on], good[:, on]; print("%-20s %-24s wrong %5.1f of accepted %5.1f right %5.1f" % (k, nm, 100 * (x & b).sum() / b.sum(), 100 * (x & b).sum() / x.sum(), 100 * (x & g).sum() / g.sum()))
