import sys, os, time, json
from multiprocessing import Pool
from arm import *
MARGINS = dict(limb=(5, 2, 2 * 6.6 / 60), arousal=(5, 2, 2 * 19.5 / 60), respiration=(5, 2, 2 * 42.4 / 60)); GUARD, LOOK = .8, .9; TAG = sys.argv[1] if len(sys.argv) > 1 else "limb"; MARGIN = MARGINS[TAG]; ORDER = [q for c in TRIPLES for q in ((c[0], c[1], c[2]), (c[0], c[2], c[1]), (c[1], c[2], c[0]))]
RULES = {"one reader": ("one", 1.), "one reader, guard 0.8": ("one", .8), "two readers and a third": ("three", 1.), "two readers and a third, guard 0.8": ("three", .8), "with the second look, guard 0.8": ("look", .8), "with the second look, guard 0.9": ("look", .9), "with the second look, guard 1": ("look", 1.)}


def versions():
    if TAG == "limb": import pairs as Q; D = Data("limb"); P = [(a, b, "development") for a, b in Q.pairs(D.V)]; return D, P + [(b, a, c) for a, b, c in P]
    D = Data.__new__(Data); D.o = SETS[TAG]; D.size = D.o["size"]; Z = [np.load(f"{HERE}/final_{TAG}_SN{s}.npz") for s in range(1, 6)]; D.E = [np.stack([z[f"expert {k}"] for k in range(1, 13)]) for z in Z]; P = json.load(open(f"{HERE}/final_{TAG}_pairs.json")); D.V = sorted({v for a, b, _ in P for v in (a, b)}); D.D = [{k: z[k] for k in D.V} for z in Z]; D.h = np.array([z["expert 1"].size * D.size / 3600 for z in Z]); g = 1 / (1 + D.h / H0); D.rate = g / (D.h * g).sum(); D.R = {k: [edges(d[k]) for d in D.D] for k in D.V}; D.C = {k: [np.r_[0, np.cumsum(d[k])] for d in D.D] for k in D.V}; return D, [tuple(p) for p in P]


def parts(A, a, b):
    X = np.zeros((5, 4))
    for i, d in enumerate(A): r, o = d[a], d[b]; X[i] = (r[0] & ~o[0]).sum() - (o[0] & ~r[0]).sum(), (r[0] | o[0]).sum(), o[1] - r[1], o[2] - r[2]
    return X


def measure(X, h, c=np.ones(5), events=False):
    L, K, F, T = np.moveaxis(X, -1, 0); v = c * (K > 0) / (1 if events else 1 + (np.maximum(K, 1) - 1) * RHO); q = (v * K).sum(-1); g = c / (1 if events else 1 + h / H0); r = g / (h * g).sum(); return np.max([100 * np.divide((v * L).sum(-1), q, out=np.zeros_like(q), where=q > 0) / MARGIN[0], (F * r).sum(-1) / MARGIN[1], (T * r).sum(-1) / MARGIN[2]], 0)


def clip(w, m=10): n = len(w); return np.repeat(np.add.reduceat(w, np.arange(0, n, m)) > 0, m)[:n]


def init(): global D, P; D, P = versions()


def panel(q): A = D.against(majority(D.E, *q)); return np.array([parts(A, a, b) for a, b, _ in P], np.float32)


def look(q):
    a, b, c = q; Y = majority(D.E, q, 2); no = [(e[a] == 0) & (e[b] == 0) for e in D.E]; out = {}
    for r, o, _ in P:
        if (o, r) in out: x = out[o, r].copy(); x[:, [0, 2, 3]] *= -1; out[r, o] = x; continue
        out[r, o] = parts(D.against([np.where(clip((d[r] != d[o]) & n) & n & (e[c] == 1), 1, y).astype(np.int8) for d, n, e, y in zip(D.D, no, D.E, Y)], [r, o]), r, o)
    return np.array([out[r, o] for r, o, _ in P], np.float32)


def run():
    init(); t = time.time(); J = [((k,), 1) for k in range(12)] + [(c, 2) for c in TRIPLES] + [(tuple(j for j in range(12) if j not in c), 5) for c in TRIPLES] + [(range(12), 7)]
    with Pool(int(os.environ.get("WORKERS", 6)), init) as p: X = np.array(p.map(panel, J, chunksize=8)); S = np.array(p.map(look, ORDER, chunksize=10))
    np.savez_compressed(f"{HERE}/final_{TAG}_parts.npz", X=X, S=S, h=D.h, old=[p[0] for p in P], new=[p[1] for p in P], cause=[p[2] for p in P]); print(TAG, len(P), "pairs", round(time.time() - t), "s")


class Result:
    def __init__(self):
        Z = np.load(f"{HERE}/final_{TAG}_parts.npz"); self.X, self.S, self.h = Z["X"].astype(float), Z["S"].astype(float), Z["h"]; self.old, self.new, self.cause = (Z[k].astype(str) for k in ("old", "new", "cause")); self.first = np.array([q[0] for q in ORDER]); self.w = np.ones(660); u = [frozenset(p) for p in zip(self.old, self.new)]; k = {p: i for i, p in enumerate(dict.fromkeys(u))}; self.group = np.array([k[p] for p in u])

    def all(self, c=np.ones(5), events=False): m = measure(self.X, self.h, c, events); r3 = lambda x: np.repeat(x, 3, 0); three = r3(m[12:232]); return dict(one=m[:12][self.first], three=three, look=np.maximum(three, measure(self.S, self.h, c, events)), T=r3(m[232:452]), all=m[452])


def rates(V, rule, w=None, k=slice(None)):
    kind, g = rule; x, T = V[kind][:, k], V["T"][:, k]; w = np.ones_like(T) if w is None else w[:, k]; bad = T >= 1 - 1e-9; f = lambda e, z: 100 * (w * (e & z)).sum() / max((w * z).sum(), 1e-9); A = x < g - 1e-9; stop = (V["one"] if kind == "one" else V["three"])[:, k] >= 1 - 1e-9; return dict(wrong_accept=f(A, bad), right_accept=f(A, ~bad), wrong_stop=f(stop, ~bad), right_stop=f(stop, bad), not_settled=f(~A & ~stop, np.ones_like(bad)), near=f(A, bad & (T < 1.6)))


def equal(V, g=LOOK, w=None):
    T = V["T"]; w = np.ones_like(T) if w is None else w; bad = T >= 1 - 1e-9; W = lambda x, z: 100 * (w * (x & z)).sum() / max((w * z).sum(), 1e-9); a = V["look"] < g - 1e-9; t = W(a, bad); x, y = V["three"][bad], w[bad]; o = np.argsort(x, kind="stable"); c = 100 * np.cumsum(y[o]) / max(y.sum(), 1e-9); k = np.searchsorted(c, t + 1e-9); s = x[o][min(k, len(o) - 1)]; return t, W(a, ~bad), W(V["three"] < s, ~bad), s


def tables():
    R = Result(); V = R.all(); n = len(R.old); N = int(os.environ.get("BOOT", 1000)); g = np.random.default_rng(158); B = {k: [] for k in RULES}; Q = []; N0, I = np.unique(np.r_[R.old, R.new], return_inverse=True); I0, I1 = I[:n], I[n:]; e = [-99, .5, .8, 1, 1.3, 1.6, 2, 1e9]; print(TAG, n, "ordered pairs of", R.group.max() + 1, "unordered,", len(set(R.old) | set(R.new)), "versions; by M of all twelve:", pd.Series(pd.cut(V["all"], e, right=False)).value_counts().sort_index().tolist(), "from .8 to 1.6:", int(((V["all"] >= .8) & (V["all"] < 1.6)).sum()))
    for b in range(N):
        ex = np.bincount(g.integers(0, 12, 12), minlength=12); rec = np.bincount(g.integers(0, 5, 5), minlength=5).astype(float); ve = np.bincount(g.integers(0, len(N0), len(N0)), minlength=len(N0)); w = np.array([ex[list(q)].prod() for q in ORDER])[:, None] * (ve[I0] * ve[I1])[None].astype(float)
        if w.sum() == 0: continue
        U = R.all(rec); [B[k].append(list(rates(U, r, w).values())) for k, r in RULES.items()]; q = equal(U, w=w); Q.append((q[1] - q[2], q[0]))
    out = []
    for k, r in RULES.items(): x = rates(V, r); lo, hi = np.nanpercentile(B[k], [2.5, 97.5], axis=0); out.append(dict(rule=k, **{m: f"{v:.1f} [{a:.1f}, {b:.1f}]" for (m, v), a, b in zip(x.items(), lo, hi)}))
    print(pd.DataFrame(out).to_string(index=False)); q = equal(V); lo, hi = np.nanpercentile([x[0] for x in Q], [2.5, 97.5]); print(f"second look at guard {LOOK}: wrong {q[0]:.2f}, right {q[1]:.1f}; a guard of {q[3]:.2f} alone has the same wrong share and accepts {q[2]:.1f}; difference {q[1]-q[2]:+.1f} [{lo:+.1f}, {hi:+.1f}]"); C = []
    for s in np.round(np.arange(.4, 1.001, .05), 2): x, y = rates(V, ("three", s)), rates(V, ("look", s)); C.append(dict(guard=s, wrong=x["wrong_accept"], right=x["right_accept"], look_wrong=y["wrong_accept"], look_right=y["right_accept"]))
    print(pd.DataFrame(C).round(1).to_string(index=False)); pd.DataFrame(C).to_csv(f"{HERE}/final_{TAG}_curve.csv", index=False)
    S = ("two readers and a third, guard 0.8", "with the second look, guard 0.9"); show = lambda name, U, k=slice(None), w=None: print(f"{name:34s}", " | ".join(" ".join(f"{v:5.1f}" for v in list(rates(U, RULES[r], w, k).values())[:5]) for r in S), "| pairs", len(R.old[k]), "M>=1", round(100 * (U["T"][:, k] >= 1).mean())); print("wrong accept, right accept, wrong stop, right stop, not settled, without and with the look"); show("main weights", V); show("weights by event", R.all(events=True)); q = pd.Series(R.cause); show("equal weight for each cause", V, w=np.ones((660, 1)) * (1 / q.map(q.value_counts())).values[None])
    for i in range(5): c = np.ones(5); c[i] = 0; show(f"without SN{i+1}", R.all(c))
    for i in range(5): show(f"only SN{i+1}", R.all(np.eye(5)[i]))
    for c in dict.fromkeys(R.cause): show("cause: " + c, V, R.cause == c)
    d = pd.DataFrame(dict(b=pd.cut(V["T"].ravel(), e, right=False), one=100. * (V["one"] < 1).ravel(), three=100. * (V["three"] < .8).ravel(), look=100. * (V["look"] < .9).ravel(), stop=100. * (V["three"] >= 1).ravel())); q = d.groupby("b").agg("mean").round(1); q["pairs"] = [int(((V["T"] >= a) & (V["T"] < b)).any(0).sum()) for a, b in zip(e[:-1], e[1:])]; print("accepted by distance from the margin\n", q.to_string()); pd.DataFrame(dict(old=R.old, new=R.new, cause=R.cause, M=V["all"], M_events=R.all(events=True)["all"], accepted=(V["three"] < .8).mean(0), with_look=(V["look"] < .9).mean(0), stopped=(V["three"] >= 1).mean(0))).round(3).to_csv(f"{HERE}/final_{TAG}_pairs.csv", index=False)


if __name__ == "__main__": (run if "tables" not in sys.argv else tables)()
