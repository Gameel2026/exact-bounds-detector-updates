import os, itertools
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); RHO, H0 = .124, .25; TRIPLES = list(itertools.combinations(range(12), 3))
SETS = {"limb": dict(size=.5, pre=1, post=1), "arousal": dict(size=1., pre=3, post=3), "respiration": dict(size=1., pre=5, post=5), "freezing": dict(size=.5, pre=8, post=6)}


def edges(y): d = np.diff(np.r_[0, np.asarray(y).astype(np.int8), 0]); return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


class Data:
    def __init__(self, tag):
        self.o = SETS[tag]; self.size = self.o["size"]; Z = [np.load(f"{HERE}/{tag}_SN{s}.npz") for s in range(1, 6)]; self.E = [np.stack([z[f"expert {k}"] for k in range(1, 13)]) for z in Z]; self.V = [k for k in Z[0].files if not k.startswith("expert") and k != "stage"]; self.D = [{k: z[k] for k in self.V} for z in Z]; M = [np.load(f"{HERE}/{tag}_more_SN{s}.npz") if os.path.exists(f"{HERE}/{tag}_more_SN{s}.npz") else None for s in range(1, 6)]; self.D = [{**d, **({k: m[k] for k in m.files} if m is not None else {})} for d, m in zip(self.D, M)]; K = [np.load(f) if os.path.exists(f) else None for f in (f"{HERE}/{tag}_fine_SN{s}.npz" for s in range(1, 6))]; self.D = [{**d, **({k: w[k] for k in w.files} if w is not None else {})} for d, w in zip(self.D, K)]; W = [np.load(f) if os.path.exists(f) else None for f in (f"{HERE}/{tag}_release_SN{s}.npz" for s in range(1, 6))]; self.D = [{**d, **({k: w[k] for k in ("release 0.2.2", "release 0.23.0", "release 0.27.3, offset_aasm")} if w is not None else {})} for d, w in zip(self.D, W)]; self.V = list(self.D[0]); self.stage = [z["stage"] for z in Z]; self.h = np.array([len(z["stage"]) * self.size / 3600 for z in Z]); g = 1 / (1 + self.h / H0); self.rate = g / (self.h * g).sum(); self.R = {k: [edges(d[k]) for d in self.D] for k in self.V}; self.C = {k: [np.r_[0, np.cumsum(d[k])] for d in self.D] for k in self.V}

    def against(self, Y, names=None):
        out = []; pre, post = self.o["pre"], self.o["post"]
        for i, y in enumerate(Y):
            s, e = edges(y); n = len(y); z = np.zeros(n + 1, np.int64); np.add.at(z, np.maximum(s - pre, 0), 1); np.add.at(z, np.minimum(e + post, n), -1); z = np.cumsum(z)[:n] > 0; cz = np.r_[0, np.cumsum(z)]; d = {}
            for k in names or self.V: a, b = self.R[k][i]; c = self.C[k][i]; d[k] = (c[e] - c[s] > 0, int((cz[b] - cz[a] == 0).sum()), (self.D[i][k][~z]).sum() * self.size / 60)
            out.append(d)
        return out

    def change(self, A, old, new, margin, parts=False):
        L, K, F, T = (np.zeros(5) for _ in range(4))
        for i, d in enumerate(A): r, o = d[old], d[new]; L[i] = (r[0] & ~o[0]).sum() - (o[0] & ~r[0]).sum(); K[i] = (r[0] | o[0]).sum(); F[i] = o[1] - r[1]; T[i] = o[2] - r[2]
        v = 1 / (1 + (np.maximum(K, 1) - 1) * RHO) * (K > 0); q = (v * K).sum(); c = 100 * (v * L).sum() / q if q else 0.; f, t = self.rate @ F, self.rate @ T; m = (c / margin[0], f / margin[1], t / margin[2]); return (max(m), c, f, t, L, K, F, T) if parts else max(m)


def majority(E, who, need): return [(e[list(who)].sum(0) >= need).astype(np.int8) for e in E]
