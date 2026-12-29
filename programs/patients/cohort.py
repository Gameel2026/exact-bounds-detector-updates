import sys, os; HERE1 = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.dirname(HERE1) + "/version2", os.path.dirname(HERE1) + "/paper"]
import numpy as np
from scipy.stats import norm, t as student
RHO_, H0_ = .124, .25


def load():
    f = HERE1 + "/cohort_freezing.npz"
    if not os.path.exists(f):
        import base as B; AA = []; names = []
        for s, p in {**{k: v for k, v in B.MAIN.items() if "external" not in k}, **B.SEEDS}.items():
            Z = B.Set(*B.read(p, os.path.dirname(HERE1) + "/version2/second", skip=set())); V = Z.Z.label([q["y"] for q in Z.S]); AA += [np.column_stack([V[k][:, 0], V[k][:, 1], V[k][:, 3] - V[k][:, 4], V[k][:, 5] + V[k][:, 4]]) for k in Z.F]; names += [s + "|" + k for k in Z.F]; h = Z.h
        np.savez(f, A=np.array(AA, float), h=h, names=names)
    Z = np.load(f); A = Z["A"]; B_ = A.copy(); B_[:, :, :3] *= -1; return np.concatenate([A, B_]), Z["h"], np.r_[Z["names"], np.char.add("reverse ", Z["names"])]


def scores(A, h, at=1., margin=(.05, 2., 240.)):
    w = 1 / (1 + h / H0_); v = (A[..., 3] > 0) / (1 + (np.maximum(A[..., 3], 1) - 1) * RHO_); return np.stack([w * (A[..., 0] / margin[2] - at * h), w * (A[..., 1] / margin[1] - at * h), v * (A[..., 2] - at * margin[0] * A[..., 3])], -1)


def under(S): t = S.sum(-2); t[..., 2] = np.where((S[..., 2] == 0).all(-1), -1., t[..., 2]); return (t < -1e-9).all(-1)


def draws(n, D, g): return np.stack([np.bincount(g.integers(0, n, n), minlength=n) for _ in range(D)]).astype(float)


def shares(S, C): return np.stack([(C @ S[..., j].T >= -1e-9).mean(0) if j < 2 else ((C @ S[..., j].T >= -1e-9) & (C @ (S[..., j] != 0).T.astype(float) > 0)).mean(0) for j in range(3)], -1)


def level(a, n): return norm.cdf(-np.sqrt(n / (n - 1)) * student.ppf(1 - a, n - 1))
