import json, numpy as np, pandas as pd
R = "STUDY/"; D = np.load("forms_decide.npz"); A = D["at"] >= 0; F = np.load(R + "af/rule/final/first_run.npz"); M, P = F["M"], F["pairs"]; new = lambda v: v[0] != "v" and not v.startswith("ArNet"); kind = np.array([int(new(x[0])) + int(new(x[1])) for x in P]); out = {}
S = dict(old=kind == 0, new=kind == 2, mix=kind == 1, all=kind >= 0)
for g, on in S.items():
    for lo, hi, nm in ((-99, .8, "in"), (.8, 1, "c1"), (1, 1.3, "c2"), (1.3, 99, "out"), (.8, 1.3, "close")):
        m = (M >= lo - (1e-9 if lo > 0 else 0)) & (M < hi - 1e-9) & on[None]; e = A[:, 0][m]
        for j, f in ((1, "trust"), (2, "inf")): x = A[:, j][m]; out[f"{g}.{nm}.{f}"] = [int(m.sum()), int(m.any(0).sum()), 100 * float((x == e).mean()), 100 * float((x & ~e).mean()), 100 * float((e & ~x).mean()), 100 * float(e.mean())]
E = pd.read_csv(R + "af/rule/final/exact_all.csv"); V = pd.read_csv("forms.csv"); E["k"] = np.where(E.group == "old", "old", "all"); E["tag"] = E.group.map({"old": "old", "new detectors alone": "new", "new against old": "mix"}); n = {"old": 262, "new": 180, "mix": 60}; own = np.load(R + "af/final/final_reserve.npz")["pairs"]; fam = lambda v: str(v).split(" ")[0] if v.startswith("ArNet") else "tenhz" if v[0] == "v" else v.split(" ")[0]
o = E.tag == "old"; E.loc[o, "old"] = [own[int(k)][0] for k in E.pair[o]]; E.loc[o, "new"] = [own[int(k)][1] for k in E.pair[o]]; E["fa"], E["fb"] = E.old.map(fam), E.new.map(fam); print(sorted(set(E.fa) | set(E.fb))); g_ = np.random.default_rng(5)
for f, nm in (("inferred", "inf"), ("trusted", "trust")):
    X = E.merge(V[V.form == f][["group", "pair", "h10"]].rename(columns={"group": "k"}), on=["k", "pair"]); assert len(X) == 255; X["w"] = X.tag.map(lambda k: n[k] / (X.tag == k).sum()); X["d"] = X.partial10 - X.h10
    for g in ("old", "new", "mix", "all"):
        Y = X if g == "all" else X[X.tag == g]; U = np.unique(np.r_[Y.fa, Y.fb]); a, b = np.searchsorted(U, Y.fa), np.searchsorted(U, Y.fb); w, d, h, x = (Y[c].values for c in ("w", "d", "h10", "partial10")); B = []
        for _ in range(4000):
            c = np.bincount(g_.integers(0, len(U), len(U)), minlength=len(U)); q = w * np.where(a == b, c[a], c[a] * c[b]) * np.bincount(g_.integers(0, len(Y), len(Y)), minlength=len(Y))
            if q.sum(): B.append([(q * d).sum() / q.sum(), 100 * (q * h).sum() / (q * x).sum()])
        B = np.percentile(B, [2.5, 97.5], axis=0); out[f"hours.{g}.{nm}"] = [float((w * d).sum() / w.sum()), *B[:, 0].tolist(), 100 * float((w * h).sum() / (w * x).sum()), *B[:, 1].tolist(), 100 * float((w * (d > 0)).sum() / w.sum())]
T = np.load("aftime.npz"); full, acc = T["full"], A[:, 0]; Ma = F["Mall"]
for g, on in S.items():
    w = acc[:, on].sum(0); x = full[on]; o = np.argsort(x); c = np.cumsum(w[o]) / w.sum(); m = w > 0; out["aftime." + g] = dict(accepted=int(w.sum()), median=float(x[o][np.searchsorted(c, .5)]), p5=float(x[o][np.searchsorted(c, .05)]), low=float(x[m].min()), fall5=100 * float(w[x < -5].sum() / w.sum()), fall10=100 * float(w[x < -10].sum() / w.sum()), pairs=int(m.sum()), pairs5=int((m & (x < -5)).sum()), good=int((Ma[on] < .8).sum()), good5=int(((Ma[on] < .8) & (x < -5)).sum())); print(g, out["aftime." + g])
    print("   acceptances behind the losses above 5%:", [(str(P[on][i][0]), str(P[on][i][1]), int(w[i]), round(float(x[i]), 1), round(float(Ma[on][i]), 2)) for i in np.flatnonzero(m & (x < -5))][:14])
json.dump(out, open("agree.json", "w"), indent=1)
for k, v in out.items():
    if not k.startswith("aftime"): print(k, np.round(v, 1).tolist())
