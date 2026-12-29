import sys, os, time, json; sys.dont_write_bytecode = True; R_ = "STUDY/"; sys.path[:0] = [R_ + "af/rule", R_ + "af/final"]
from run import *; import pandas as pd; W_ = R_ + "paper/work/"; np.seterr(all="ignore"); out = {}
F = np.load(RULE + "final/first_run.npz"); at, M, Mall, P = (F[k] for k in ("at", "M", "Mall", "pairs")); Z = load("all"); s = sets(P); T = dict(old="old pairs", new="new detectors alone", mix="new against old", all="all together"); rel = [i for i in range(len(P)) if P[i][0] == "v2.1" and P[i][1] == "v2.2"][0]
def rated(q):
    import rules as RU; g = np.random.default_rng([2027, q]); X = np.load(AF + "final/final_reserve.npz")["X"][:1]; Z = load("all"); a1, d1 = Z["A"][:1], Z["d"][:1]; R = []
    for _ in range(80): p = g.permutation(np.arange(329)); RU.tests(a1, X, Z["h"], d1, MAR, p[:150], p[150:], g, LOOKS, slopes=SLOPES, only=True, D=1000); RU.tests(a1, X, Z["h"], d1, MAR, p[:150], p[150:], g, (10, 20), slopes=SLOPES, only=True); R.append(comp(Z["A"][:, p[:150]], Z["h"][p[:150]], Z["d"][:, p[:150]], MAR).max(-1)); assert np.allclose(comp(Z["A"][:, p[150:]], Z["h"][p[150:]], Z["d"][:, p[150:]], MAR).max(-1), M[80 * q + len(R) - 1])
    return R
def main():
    global out
    if not os.path.exists(W_ + "rated.npy"):
        with Pool(4) as p: np.save(W_ + "rated.npy", np.array([x for r in p.map(rated, range(6), chunksize=1) for x in r]))
    MR = np.load(W_ + "rated.npy"); acc = at[:, 0] >= 0; rej = ~acc & (MR >= 1 - 1e-9); opn = ~acc & ~rej
    for k, v in T.items(): on = s[v]; out["state." + k] = [100 * float(x[:, on].mean()) for x in (acc, rej, opn)]
    out["release"] = [int(x[:, rel].sum()) for x in (acc, rej, opn)]; out["release_M150"] = [float(np.median(MR[:, rel])), *map(float, np.percentile(MR[:, rel], [2.5, 97.5]))]
    D = pd.read_csv(RULE + "final/exact_all.csv"); D["tag"] = D.group.map({"old": "old", "new detectors alone": "new", "new against old": "mix"}); n = {k: int(s[T[k]].sum()) for k in ("old", "new", "mix")}; D["w"] = D.tag.map(lambda k: n[k] / (D.tag == k).sum()); D["read"] = D.partial0; D["opn"] = D.partial10 - D.partial0; D["p60"] = D.partial0 + 6 * D.opn; H = pd.read_csv(AF + "final/hours_all.csv"); H = H[H.kind == "added"].set_index("pair"); D.loc[D.tag == "old", "full0"] = [H.full0[k] for k in D.pair[D.tag == "old"]]; D["f60"] = D.full0 + 6 * (D.full10 - D.full0); g = np.random.default_rng(3); OP = np.load(AF + "final/final_reserve.npz")["pairs"]; old_ = D.tag == "old"; D.loc[old_, "old"] = [OP[int(k)][0] for k in D.pair[old_]]; D.loc[old_, "new"] = [OP[int(k)][1] for k in D.pair[old_]]; fam = np.array([[FAMILY(a), FAMILY(b)] for a, b in zip(D.old, D.new)])
    def ratio(d, w): return 100 * (w * d.partial10).sum() / (w * d.full10).sum()
    for k in ("old", "new", "mix", "all"):
        on = np.ones(len(D), bool) if k == "all" else (D.tag == k).values; d = D[on]; w = d.w.values; f = fam[on]; U = np.unique(f); B = []
        for _ in range(4000):
            c = dict(zip(U, np.bincount(g.integers(0, len(U), len(U)), minlength=len(U)))); q = np.array([c[a] if a == b else c[a] * c[b] for a, b in f]) * np.bincount(g.integers(0, len(d), len(d)), minlength=len(d)); 
            if (q * w).sum(): B.append(ratio(d, w * q))
        B1 = [ratio(d, w * np.bincount(g.integers(0, len(d), len(d)), minlength=len(d))) for _ in range(4000)]
        m = lambda c: float((w * d[c]).sum() / w.sum()); out["time." + k] = dict(ratio=ratio(d, w), families=np.percentile(B, [2.5, 97.5]).tolist(), cases=np.percentile(B1, [2.5, 97.5]).tolist(), read=m("read"), openings=m("opn") * 360, full=m("full10"), h60=m("p60"), f60=m("f60"), slower=(m("full10") - m("opn")) / m("read"), slower60=(m("f60") - 6 * m("opn")) / m("read"), each=100 * float((w * d.partial10 / d.full10).sum() / w.sum()))
    G = np.load(RULE + "final/all_grids.npz", allow_pickle=True)["G"].item(); V = sorted(G["O"][0]); at_ = {v: i for i, v in enumerate(V)}; tp = np.zeros((len(V), 329)); ty = np.zeros(329)
    for r in range(len(G["n"])):
        m = G["n"][r]; y = np.unpackbits(G["y"][r])[:m]; ty[G["at"][r]] += y.sum()
        for v in V: tp[at_[v], G["at"][r]] += (np.unpackbits(G["O"][r][v])[:m] & y).sum()
    a, b = np.array([at_[x[0]] for x in P]), np.array([at_[x[1]] for x in P]); full = 100 * (tp[b].sum(1) - tp[a].sum(1)) / tp[a].sum(1); pts = 100 * (tp[b].sum(1) - tp[a].sum(1)) / ty.sum(); pt = 100 * np.divide(tp, ty, out=np.full_like(tp, np.nan), where=ty > 0); patient = np.nanmean(pt[b] - pt[a], 1); np.savez(W_ + "aftime.npz", full=full, pts=pts, patient=patient, tp=tp, ty=ty, V=V)
    for k in ("old", "new", "all"):
        on = s[T[k]]; w = acc[:, on].sum(0); x = full[on]; o = np.argsort(x); c = np.cumsum(w[o]) / w.sum(); q = lambda z: float(x[o][np.searchsorted(c, z)]); gd = Mall[on] < .8; out["aftime." + k] = dict(accepted=int(w.sum()), median=q(.5), p5=q(.05), p25=q(.25), p75=q(.75), p95=q(.95), lowest=float(x[w > 0].min()), fall5=100 * float(w[x < -5].sum() / w.sum()), fall10=100 * float(w[x < -10].sum() / w.sum()), fall2=100 * float(w[x < -2].sum() / w.sum()), gained=100 * float(w[x > 0].sum() / w.sum()), pairs_good=int(gd.sum()), good_fall5=int((x[gd] < -5).sum()), good_fall10=int((x[gd] < -10).sum()), pts_low=float(pts[on][w > 0].min()))
    out["aftime.release"] = [float(full[rel]), float(pts[rel]), float(patient[rel])]; o = np.argsort(full + 1e9 * (acc.mean(0) < .1)); out["aftime.worst"] = [[*map(str, P[i][:3]), round(float(full[i]), 1), round(float(pts[i]), 1), round(float(patient[i]), 1), round(float(Mall[i]), 2), round(100 * float(acc[:, i].mean()))] for i in o[:25]]
    json.dump(out, open(W_ + "small.json", "w"), indent=1); [print(k, v) for k, v in out.items() if k != "aftime.worst"]; [print(x) for x in out["aftime.worst"]]

if __name__ == '__main__': main()
