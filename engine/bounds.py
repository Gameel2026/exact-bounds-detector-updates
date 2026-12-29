import os, ctypes; HERE3 = os.path.dirname(os.path.abspath(__file__))
import numpy as np
from scipy.stats import norm, t as student
RHO_, H0_ = .124, .25


def draws(n, D, g): return np.stack([np.bincount(g.integers(0, n, n), minlength=n) for _ in range(D)]).astype(float)


def level(a, n): return norm.cdf(-np.sqrt(n / (n - 1)) * student.ppf(1 - a, n - 1))


L = ctypes.CDLL(HERE3 + "/" + os.environ.get("ENGINE", "eng13") + ".dll"); ptr = lambda a: a.ctypes.data_as(ctypes.c_void_p); FIXED = dict(batch=40, frac=.1)


class Night:
    def __init__(self, parts, h, size, pre, post, margin, clip=10, den=None):
        self.n, self.pre, self.post, self.margin, self.clip = [], pre, post, margin, clip; self.h = np.asarray(h, float); N = len(h); pad = max(1, -(-max(pre, post) // clip)) * clip; self.where = [None] * len(parts); k = 0
        for i in range(N):
            m = 0
            for j in [j for j, q in enumerate(parts) if q["i"] == i]: w = len(parts[j]["y"]); W = -(-w // clip) * clip; self.where[j] = (k + m, w); m += W + pad
            self.n.append(max(m, clip)); k += self.n[-1]
        self.n = np.array(self.n, np.int32); self.size = k; self.known = np.ones(k, np.int8)
        for a, w in self.where: self.known[a:a + w] = 0
        self.clips = sum(-(-w // clip) for a, w in self.where); g = 1 / (1 + self.h / H0_); d = self.h if den is None else np.asarray(den, float); self.rate = g / (d * g).sum(); self.own = d * g; self.wt = self.rate * size / 60 / margin[2]; self.wf = self.rate / margin[1]; self.C, self.extra, self.m = None, np.zeros(3), margin[0] - 1e-7

    def flat(self, L_):
        x = np.zeros(self.size, np.int8)
        for (a, w), v in zip(self.where, L_): x[a:a + w] = v
        return x

    def cohort(self, D=1000, a=.05, seed=158, widened=True, extra=0.): self.extra = np.array([0, 0, extra * (1 - self.margin[0])]); self.C = draws(len(self.h), D, np.random.default_rng(seed)); self.lev = level(a, len(self.h)) if widened else a

    def run(self, r, o, y, dis, pool=None, second=False, batch=40, frac=.1, enough=1, late=1, maxw=3, seed=0, guard=.8, want=False, prior=None, opening=None, first=30., growth=.1, switch=0., readers=2, plan=1., lean=0.):
        opt = np.zeros(24); opt[21] = plan; opt[22] = lean; opt[[1, 4, 5, 8, 9, 10, 11, 13]] = batch, 1, 1, maxw, seed, frac, late, enough; opt[2] = pool is not None; opt[15:21] = 0 if opening is None else (1, opening, first, growth, switch, readers); pool = np.zeros(self.size, np.float32) if pool is None else pool; out = np.zeros(30); rt = np.zeros(self.size, np.int8); L.known(ptr(self.known)); e_ = getattr(self, 'each', None); L.each(ptr(np.ascontiguousarray(e_, float)) if second and e_ is not None else None); L.prior(None if prior is None else ptr(prior)); hasattr(L, 'extra') and L.extra(ptr(self.extra if second else np.zeros(3))); C = np.ascontiguousarray(self.C) if second else np.zeros(1); L.cohort(len(C) if second else 0, ptr(C), ctypes.c_double(self.lev if second else 0), ptr(self.own))
        L.run(len(self.n), ptr(self.n), ptr(r), ptr(o), ptr(y), ptr(dis), ptr(pool), ptr(self.wt), ptr(self.wf), ctypes.c_double(self.m), ctypes.c_double(guard), ctypes.c_double(RHO_), self.pre, self.post, self.clip, ptr(opt), ptr(out), ptr(rt)); q = dict(verdict=int(out[0]), full=int(out[7]), each=100 * out[1] / self.clips, third=100 * out[2] / self.clips, first=100 * out[11] / self.clips if out[11] else 100 * out[1] / self.clips, M=out[4:7].max(), batches=int(out[8]), opened=int(out[18]), opened3=int(out[19]), seen=out[20], opens=out[21], whole=int(out[22]), near=out[23], idle=int(out[10])); return (q, rt) if want else q
