import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE]
import numpy as np


def ev(x): d = np.diff(np.r_[0, np.asarray(x).astype(np.int8), 0]); return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def feats(r, o): a, b = ev(r); c, d = ev(o); R, O = np.r_[0, np.cumsum(r)], np.r_[0, np.cumsum(o)]; return [float(np.sum(o)) - float(np.sum(r)), len(c) - len(a), int((O[b] == O[a]).sum()), int((R[d] == R[c]).sum()), len(a), len(c)]


if __name__ == "__main__":
    if sys.argv[1] == "neonates":
        V = np.load(HERE + "/neonates/versions.npz"); P = np.load(HERE + "/neonates/pairs.npz"); X = {}; W = {(k, i): V["%d_%d" % (k, i)] for k in range(P["T"].shape[0]) for i in range(79)}; np.savez(HERE + "/proxy_neonates.npz", X=np.array([[feats(W[a, i], W[b, i]) for i in range(79)] for a, b in zip(P["old"], P["new"])]))
    else:
        from cohort import *; import base as B; out = []
        for s, p in {**{k: v for k, v in B.MAIN.items() if "external" not in k}, **B.SEEDS}.items():
            Z = B.Set(*B.read(p, os.path.dirname(HERE) + "/version2/second", skip=set())); n = len(Z.h)
            for k in Z.F:
                T = np.zeros((n, 6))
                for q in Z.parts(k): T[int(q["i"])] += feats(np.asarray(q["r"], np.int8), np.asarray(q["o"], np.int8))
                out.append(T)
        A = np.array(out); R = A.copy(); R[..., :2] *= -1; R[..., [2, 3, 4, 5]] = A[..., [3, 2, 5, 4]]; np.savez(HERE + "/proxy_freezing.npz", X=np.concatenate([A, R]))
