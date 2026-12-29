from run import *; sys.path[:0] = [ROOT + "patients/time", AF + "final"]; import hours as HO, pandas as pd; HO.AF = RULE
def case(q):
    kind, k = q
    if kind == "new": r = HO.go(("all", k, 150, LOOKS, 0))
    else: r = {}
    Z = load("all" if kind == "new" else "old"); p = np.random.default_rng([31, k, 0]).permutation(329); Ds = tuple(draws(n, 1000, np.random.default_rng([158, n])).astype(np.float32) for n in LOOKS); at, H, AH = decide(Z, p, Ds, range(9), np.array([k])); r.update(group=kind, pair=k, **{"at %s" % m: int(at[j, 0]) for j, m in enumerate(METHODS)}, **{"h %s" % m: float(hours(H[j, 0], 10)) for j, m in enumerate(METHODS)}); return r
if __name__ == "__main__":
    np.seterr(all="ignore"); W = int(sys.argv[1]); t = time.time(); P = np.load(RULE + "final/all.npz")["pairs"]; s = sets(P); g = np.random.default_rng(31); K = np.r_[np.sort(g.choice(np.flatnonzero(s["new detectors alone"]), 105, replace=False)), np.sort(g.choice(np.flatnonzero(s["new against old"]), min(45, s["new against old"].sum()), replace=False))]; f = RULE + "final/exact.csv"; done = set(pd.read_csv(f).pair) if os.path.exists(f) else set(); R = pd.read_csv(f).to_dict("records") if done else []; o = pd.read_csv(AF + "final/hours_all.csv"); o = o[o.kind == "added"]
    with Pool(W) as p:
        for r in p.imap_unordered(case, [("new", int(k)) for k in g.permutation(K) if k not in done]): R.append(r); pd.DataFrame(R).to_csv(f, index=False); time.time() - t > float(sys.argv[2]) and sys.exit("stopped at %d" % len(R))
        O = pd.DataFrame(p.map(case, [("old", int(k)) for k in o.pair]))
    O["partial10"], O["full10"], O["verdict"], O["partial0"], O["partial20"] = (o[c].values for c in ("partial10", "full10", "verdict", "partial0", "partial20")); D = pd.DataFrame(R); D["group"] = np.where(s["new detectors alone"][D.pair], "new detectors alone", "new against old"); D = pd.concat([D, O]); D.to_csv(RULE + "final/exact_all.csv", index=False)
    for k, d in D.groupby("group"): print(k, "cases", len(d), "| verdict of the exact limits equal to the full rating", int(((d.verdict == 1) == (d["at full rating"] >= 0)).sum()), "| hours full %.1f, exact limits %.1f (0, 20 s: %.1f, %.1f), median %.1f" % (d.full10.mean(), d.partial10.mean(), d.partial0.mean(), d.partial20.mean(), d.partial10.median()), "|", " | ".join("%s %.1f (%d accepted, median %.1f)" % (m, d["h " + m].mean(), (d["at " + m] >= 0).sum(), d["h " + m].median()) for m in METHODS))
    print(round(time.time() - t), "s")
