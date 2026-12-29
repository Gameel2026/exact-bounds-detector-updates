import json, re, numpy as np, csv, os
R = "STUDY/"; T = lambda f: open(R + f, encoding="utf-8", errors="replace").read(); N = {}
def put(k, v, d=1, src=""): N[k] = dict(v=v if isinstance(v, str) else f"{v:,.{d}f}", raw=None if isinstance(v, str) else float(v), src=src)
def rx(p, f, *k, d=None):
    m = re.search(p, T(f), re.M); assert m, (p, f)
    for a, b in zip(k, m.groups()): N[a] = dict(v=f"{float(b):,.{d}f}" if d is not None else b, raw=float(b), src=f)
F = json.load(open("facts_af.json")); rel = F["release"]; f = "audit/recount.txt"
rx(r"v2\.1\s+to v2\.2\s+event F1\s+([\d.]+) to\s+([\d.]+) .*time F1\s+([\d.]+) to\s+([\d.]+) \| found\s+([\d.]+) to\s+([\d.]+)% \| detections without an event\s+(\d+) to\s+(\d+) \| M ([\d.]+)", f, "f1old", "f1new", "tf1old", "tf1new", "foundold", "foundnew", "falseold", "falsenew", "relM")
ev = F["events"]; put("events", ev, 0); put("foundoldn", 2360, 0); put("foundnewn", 2262, 0); assert round(100 * 2360 / ev, 1) == N["foundold"]["raw"] and round(100 * 2262 / ev, 1) == N["foundnew"]["raw"] and 2360 - 2262 == rel["net"]; put("precold", 100 * (1 - 204 / 1238)); put("precnew", 100 * (1 - 128 / 1218)); assert [round(200 / (1 / a + 1 / b), 1) for a, b in ((2360 / ev, 1034 / 1238), (2262 / ev, 1090 / 1218))] == [.840, .850] or [round(200 / (1 / a + 1 / b), 1) for a, b in ((2360 / ev, 1034 / 1238), (2262 / ev, 1090 / 1218))] == [84.0, 85.0]; put("net", rel["net"], 0); put("touched", rel["touched"], 0); put("netpct", rel["plain"]); put("netw", rel["weighted"]); put("netwlo", 3.3); put("netwhi", 8.6); put("netplo", 1.9); put("netphi", 7.5); put("relover", 73, 0); put("lostpat", rel["patients_lost"], 0); put("gainpat", rel["patients_gained"], 0)
rx(r"AF\s+v2\.1.*?found\s+[\d.]+ to", f)
for k, x in (("f1loose0", "0.0"), ("f1loose1", "1.0")): rx(r"event F1 may fall by " + re.escape(x) + r": accepted (\d+)% of the unacceptable, (\d+)% of those below", f, k + "w", k + "r")
Q = np.load(R + "af/rule/final/first_run.npz"); at, H, M, Mall, P = (Q[k] for k in ("at", "H", "M", "Mall", "pairs")); FD = np.load("forms_decide.npz"); at = at.copy(); assert (FD["at"][:, 0] == at[:, 0]).all(); at[:, 1:5] = FD["at"][:, [1, 2, 4, 5]]; ok = at >= 0; bad, good = M >= 1 - 1e-9, M < .8 - 1e-9; new = lambda v: v[0] != "v" and not v.startswith("ArNet"); kind = np.array([int(new(x[0])) + int(new(x[1])) for x in P]); c = P[:, 2]; upd = c != "replacement"; put("divisions", M.shape[0], 0)
METH = dict(full=0, trust=1, inf=2, half=3, dbl=4, rule=5, rulefull=6)
def group(tag, on):
    put(f"{tag}.n", on.sum(), 0); put(f"{tag}.bad", (Mall[on] >= 1).sum(), 0); put(f"{tag}.good", (Mall[on] < .8).sum(), 0); put(f"{tag}.close", ((Mall[on] >= .8) & (Mall[on] < 1.6)).sum(), 0); put(f"{tag}.mid", ((Mall[on] >= .8) & (Mall[on] < 1)).sum(), 0)
    for m, j in METH.items():
        x, b, g = ok[:, j][:, on], bad[:, on], good[:, on]; put(f"{tag}.{m}.w", 100 * (x & b).sum() / max(b.sum(), 1)); put(f"{tag}.{m}.a", 100 * (x & b).sum() / max(x.sum(), 1)); put(f"{tag}.{m}.r", 100 * (x & g).sum() / g.sum() if g.sum() else float("nan"))
for t, on in dict(old=kind == 0, new=kind == 2, mix=kind == 1, all=kind >= 0, upd=upd, rep=~upd).items(): group(t, on)
for t, k0, k in (("old.release", 0, "release"), ("old.repl", 0, "replacement"), ("old.train", 0, "training again"), ("old.set", 0, "decision setting"), ("new.repl", 2, "replacement"), ("new.window", 2, "window length"), ("new.set", 2, "decision setting")): group(t, (kind == k0) & (c == k))
B = [-1e9, .8, 1, 1.3, 1.6, 3, 1e9]
for s, on in (("dist", upd), ("distold", (kind == 0) & upd), ("distnew", (kind == 2) & upd)):
    for i, (lo, hi) in enumerate(zip(B, B[1:])):
        m = (M[:, on] >= lo - 1e-9 * (lo > 0)) & (M[:, on] < hi - 1e-9); put(f"{s}{i}.n", ((Mall[on] >= lo) & (Mall[on] < hi)).sum(), 0)
        for me in ("full", "inf", "trust"): put(f"{s}{i}.{me}", 100 * ok[:, METH[me]][:, on][m].mean() if m.sum() else float("nan"))
i = [k for k in range(len(P)) if P[k][0] == "v2.1" and P[k][1] == "v2.2"][0]; put("relacc", ok[:, 0, i].sum(), 0); assert abs(Mall[i] - rel["M"]) < 1e-3
f = "af/rule/run_all.txt"; t = T(f); 
for tag, a in (("new", "## new detectors alone"), ("old", "## old pairs"), ("all", "## all")):
    b = t[t.index(a):]; m = re.search(r"interval, patients and families: full rating\s+of unacceptable \[([\d.]+), ([\d.]+)\] \| of accepted \[([\d.]+), ([\d.]+)\] \| right \[([\d.]+), ([\d.]+)\]", b)
    for k, v in zip(("wlo", "whi", "alo", "ahi", "rlo", "rhi"), m.groups()): N[f"{tag}.{k}"] = dict(v=v, raw=float(v), src=f)
f = "af/final/main.txt"; rx(r"^  added {20,}([\d.]+) \[([\d.]+), ([\d.]+)\] \|\s+([\d.]+) \[([\d.]+), ([\d.]+)\] \|\s+([\d.]+) \[([\d.]+), ([\d.]+)\]", f, "main.w", "pat.wlo", "pat.whi", "main.a", "pat.alo", "pat.ahi", "main.r", "pat.rlo", "pat.rhi"); assert (N["main.w"]["v"], N["main.a"]["v"], N["main.r"]["v"]) == (N["old.full.w"]["v"], N["old.full.a"]["v"], N["old.full.r"]["v"])
for n in (10, 20, 40, 80, 120, 150):
    for k in ("guard", "patients"): rx(rf"^  {k} {n} +([\d.]+) \[.*?\|\s+([\d.]+) \[.*?\|\s+([\d.]+) \[", f, f"{k}{n}.w", f"{k}{n}.a", f"{k}{n}.r")
rx(r"^  added, with unrated +([\d.]+) \[.*?\|\s+([\d.]+) \[.*?\|\s+([\d.]+) \[", f, "unr.w", "unr.a", "unr.r"); rx(r"looks when M < 0\.8: (\d+)", f, "patused"); rx(r"added, no additional patient +([\d.]+) \[.*?\|\s+([\d.]+) \[.*?\|\s+([\d.]+) \[", f, "noadd.w", "noadd.a", "noadd.r")
for k, x in (("half", "0.5"), ("double", "2")): rx(rf"# margins x {re.escape(x)}[^\n]*\n[^\n]*\n[^\n]*\n  added +([\d.]+) \|\s+([\d.]+) \|\s+([\d.]+)", f, f"mar{k}.w", f"mar{k}.a", f"mar{k}.r")
for k, x in (("s60", "60"), ("s360", "360"), ("nofl", "noflutter")): f = f"af/final/main_{x}.txt"; rx(r"unacceptable (\d+) below 0\.8 (\d+)", f, f"{k}.bad", f"{k}.good"); rx(r"^  added {20,}([\d.]+) .*?\|\s+([\d.]+) .*?\|\s+([\d.]+)", f, f"{k}.w", f"{k}.a", f"{k}.r")
t = T("af/final/main.txt")
for k, x in (("be", "Belgium"), ("jp", "Japan"), ("us", "USA")):
    m = re.search(rf"# decided on {x} .*?\n  added +([\d.]+) \|\s+([\d.]+) \|\s+([\d.]+)", t, re.S); [N.__setitem__(f"from{k}.{u}", dict(v=q, raw=float(q), src="af/final/main.txt")) for u, q in zip("war", m.groups())]
f = "af/final/solutions.txt"
for n in (0, 20): rx(rf"all steps to another country, with {n} local patients wrong of the unacceptable ([\d.]+) \| of the accepted ([\d.]+) \| right ([\d.]+)", f, f"loc{n}.w", f"loc{n}.a", f"loc{n}.r")
rx(r"size     150\s+guard M < 0\.5\s+wrong of the unacceptable\s+([\d.]+) \| of the accepted\s+([\d.]+) \| right\s+([\d.]+)", f, "g5.w", "g5.a", "g5.r")
f = "af/final/equal_hours.txt"; rx(r"with 20 expert hours: right acceptance full rating ([\d.]+), partial rating ([\d.]+)", f, "h20full", "h20exact"); rx(r"with 30 expert hours: right acceptance full rating ([\d.]+), partial rating ([\d.]+)", f, "h30full", "h30exact")
for k, x in (("old", "old"), ("new", "new detectors alone"), ("mix", "new against old")):
    h = F["hours " + x]; [put(f"{k}.h.{a}", h[b]) for a, b in (("full", "full"), ("exact", "exact"), ("exact0", "exact0"), ("exact20", "exact20"), ("inf", "inferred"), ("trust", "trusted"), ("rule", "rule"))]; [put(f"{k}.h.{a}", h[b], 0) for a, b in (("cases", "cases"), ("share", "share"), ("over50", "over50"), ("over100", "over100"), ("long", "longest10"))]
    rx(rf"^{re.escape(x)} +cases +\d+ .*?exact +[\d.]+ \(\d+%\) median ([\d.]+), 95th ([\d.]+)", "af/rule/same.txt", f"{k}.h.med", f"{k}.h.p95")
    b = T("af/rule/same.txt"); b = b[re.search(rf"^{re.escape(x)} +cases", b, re.M).start():]; q_ = re.search(r"\n\S[^\n]*cases +\d+", b[1:]); b = b[:q_.start() + 1]
    for a in ("accepted", "open", "rejected"):
        m = re.search(rf"{a} +(\d+) cases: exact ([\d.]+), rule [\d.]+, full ([\d.]+)", b)
        if m: [N.__setitem__(f"{k}.h.{a}.{u}", dict(v=v, raw=float(v), src="same.txt")) for u, v in zip(("n", "x", "f"), m.groups())]
rx(r"^cases (\d+) verdict equal to full (\d+)", "af/final/hours.out", "frozencases", "frozenequal"); rx(r"^added .*?% of full (\d+) (\d+) (\d+) .*?largest (\d+), (\d+);", "af/final/hours.out", "sh0", "sh10", "sh20", "old.h.long10", "old.h.long20")
for k, a in (("full", "full10"), ("exact", "partial10"), ("inf", "h shared output inferred"), ("trust", "h shared output trusted"), ("rule", "h rule, abandoning")): rx(rf"weighted to all 502 pairs: {re.escape(a)} +([\d.]+)", "af/rule/same.txt", f"all.h.{k}")
for k in ("full", "exact"): put(f"all.h.{k}r", N[f"all.h.{k}"]["raw"], 0)
put("all.h.share", 100 * N["all.h.exact"]["raw"] / N["all.h.full"]["raw"], 0); put("all.h.cases", 255, 0)
rx(r"^all cases +cases 255 .*?same verdict (\d+), rule (\d+)", "af/rule/same.txt", "all.h.same", "all.h.rulesame")
D = list(csv.DictReader(open(R + "af/final/hours_all.csv"))); D = [x for x in D if x["kind"] == "added"]; put("rated12", 100 * sum(float(x["seen_h"]) for x in D) / sum(float(x["whole"]) or float(x["hours"]) for x in D), 0)
for tag, k in (("ar", "arousal"), ("re", "respiration")):
    if os.path.exists(f"sleep_{k}.json"):
        S = json.load(open(f"sleep_{k}.json"))
        for m, s in (("full", "full"), ("inf", "inferred"), ("trust", "trusted")): put(f"{tag}.{m}.w", S[s]["wrong"]); put(f"{tag}.{m}.r", S[s]["right"]); put(f"{tag}.{m}.eq", S[s]["equal"]); put(f"{tag}.{m}.a", S[s]["accepted"])
        put(f"{tag}.share", 100 * S["share"][0], 0); [put(f"{tag}.{a}", v, 0) for a, v in zip(("n", "bad", "good", "close"), S["pairs"])]; [put(f"{tag}.{p}{a}", v) for p, q_ in (("", "interval"), ("i", "interval_inferred"), ("t", "interval_trusted")) if q_ in S for a, v in zip(("wlo", "whi", "rlo", "rhi"), sum(S[q_], []))]; [put(f"{tag}.{a}", v) for a, v in zip(("dlo", "dhi"), S.get("interval_difference", []))]
    rx(r"^40 .*?each +([\d.]+) \[([\d.]+), ([\d.]+)\] 90%: +([\d.]+) \| third ([\d.]+) .*?equal to full (\d+)", f"patients/order/saving_{k}.txt", f"{tag}.night", f"{tag}.nightlo", f"{tag}.nighthi", f"{tag}.night90", f"{tag}.third", f"{tag}.same")
    rx(rf"^{k} \d+ ordered pairs of \d+ unordered, (\d+) versions", f"second_event/final_{k}.txt", f"{tag}.versions")
for a, b, k in (("0.2.2", "0.2.6", "r1"), ("0.2.6", "0.2.8", "r2")): rx(rf"respiration  release {re.escape(a)}\s+to release {re.escape(b)}\s+event F1\s+([\d.]+) to\s+([\d.]+) .*?\| M ([\d.]+)", "audit/recount.txt", k + ".old", k + ".new", k + ".M")
put("patients", 329, 0); put("recordings", 349, 0); put("hours", F["hours"], 0); [put("n" + a, F["patients"][b], 0) for a, b in (("be", "Belgium"), ("jp", "Japan"), ("us", "USA"))]; put("women", F["sex_belgium"]["female"] + F["sex_japan"]["F"], 0); put("sexknown", sum(F["sex_belgium"].values()) + sum(F["sex_japan"].values()), 0)
put("draws", 1000, 0); put("ar.margin", .65, 2); put("re.margin", 1.41, 2); put("men", N["sexknown"]["raw"] - N["women"]["raw"], 0); put("re.missing", 100 - N["re.share"]["raw"], 0); put("ar.missing", 100 - N["ar.share"]["raw"], 0)
put("old.versions", len({x for r_ in P[kind == 0][:, :2] for x in r_}), 0); put("new.versions", len({x for r_ in P[kind == 2][:, :2] for x in r_}), 0); put("rule.loss", max(N[f"{g}.full.r"]["raw"] - N[f"{g}.rule.r"]["raw"] for g in ("old", "new", "all")))
put("old.h.fullr", N["old.h.full"]["raw"], 0); put("old.h.exactr", N["old.h.exact"]["raw"], 0)
for n in (10, 20, 40, 80, 120, 150): rx(rf"^fixed +n +{n} cases 105 .*?full ([\d.]+) partial [\d.]+ / ([\d.]+) /", "af/final/hours.out", f"size{n}.f", f"size{n}.x")
for k, w in (("ev", "event"), ("ti", "time")):
    for a, b in (("0", "0.0"), ("05", "0.5"), ("1", "1.0"), ("2", "2.0")): m = re.search(rf"{w} F1 may fall by {re.escape(b)}: accepted (\d+)% of the unacceptable, (\d+)% of those", T("audit/recount.txt")); N[k + a] = dict(v=f"{m[1]} / {m[2]}", raw=None, src="audit/recount.txt")
for k, x in (("marhalf", .5), ("mardouble", 2.)): put(k + ".bad", (Mall[kind == 0] / x >= 1).sum(), 0)
for k in ("s60", "s360"): b = T(f"af/final/main_{k[1:]}.txt"); N[k + ".n"] = dict(v=re.search(r"pairs (\d+) unacceptable", b)[1], raw=float(re.search(r"pairs (\d+) unacceptable", b)[1]), src="main")
R_ = re.findall(r"^ +(v[\d.]+) +to (v[\d.]+) +M (-?[\d.]+) verdict (\d) after (\d+) patients \| full ([\d.]+) h, partial [\d.]+ / ([\d.]+) /", T("af/final/hours.out"), re.M); assert len(R_) == 12; json.dump([[f"{a[1:]} to {b[1:]}", m.replace("-", "−"), {"1": "accepted", "2": "open", "3": "rejected"}[q], n, x, y] for a, b, m, q, n, x, y in R_], open("releases.json", "w"))
S = json.load(open("sleep_respiration.json")); put("re.diff", S["inferred"]["wrong"] - S["full"]["wrong"]); S = json.load(open("sleep_arousal.json")); put("ar.diff", S["inferred"]["wrong"] - S["full"]["wrong"])
j = (Mall >= 1) & (kind == 0) & (c == "training again"); print("training", P[j].tolist()); print("beyond three", [(ok[:, METH[m]][:, upd][M[:, upd] >= 3 - 3e-9].sum(), (M[:, upd] >= 3 - 3e-9).sum()) for m in ("full", "inf", "trust")])
X = np.load("trace.npz"); put("tr.end", X["hours"][-1], 0); put("tr.full", X["full"], 0); put("tr.M", X["M"].max(), 2)
for g_, on in dict(old=kind == 0, new=kind == 2, mix=kind == 1, all=kind >= 0).items():
    for m_, j_ in (("trust", 1), ("inf", 2)): put(f"{g_}.{m_}.same", 100 * (ok[:, j_][:, on] == ok[:, 0][:, on]).mean())
V_ = list(csv.DictReader(open("forms.csv"))); E_ = list(csv.DictReader(open(R + "af/rule/final/exact_all.csv"))); G_ = {("old" if x["group"] == "old" else "all", int(float(x["pair"]))): dict(old="old").get(x["group"], "new" if x["group"].startswith("new d") else "mix") for x in E_}; NP = dict(old=int((kind == 0).sum()), new=int((kind == 2).sum()), mix=int((kind == 1).sum()))
for m_, f_ in (("inf", "inferred"), ("trust", "trusted")):
    for x_ in (0, 10, 20):
        H_ = {g_: [float(x["h%d" % x_]) for x in V_ if x["form"] == f_ and G_[x["group"], int(x["pair"])] == g_] for g_ in NP}; assert [len(H_[g_]) for g_ in ("old", "new", "mix")] == [105, 105, 45], {g_: len(z) for g_, z in H_.items()}
        for g_ in NP: put(f"{g_}.h.{m_}" + ("" if x_ == 10 else str(x_)), np.mean(H_[g_]))
        put(f"all.h.{m_}" + ("" if x_ == 10 else str(x_)), sum(NP[g_] * np.mean(H_[g_]) for g_ in NP) / sum(NP.values()))
    for g_ in NP: z_ = [x for x in V_ if x["form"] == f_ and G_[x["group"], int(x["pair"])] == g_]; put(f"{g_}.h.{m_}.med", np.median([float(x["h10"]) for x in z_]))
put("rule.newshare", 100 * N["new.h.rule"]["raw"] / N["new.h.full"]["raw"], 0); put("rule.allshare", 100 * N["all.h.rule"]["raw"] / N["all.h.full"]["raw"], 0)
S_ = json.load(open("small.json")); [put(f"{g_}.state{i_}", z_) for g_ in ("old", "new", "mix", "all") for i_, z_ in zip("aro", S_["state." + g_])]; [put(k_, z_, 0) for k_, z_ in zip(("rel.acc", "rel.rej", "rel.open"), S_["release"])]; assert S_["release"][0] == N["relacc"]["raw"]
for g_ in ("old", "new", "mix", "all"): z_ = S_["time." + g_]; put(g_ + ".t.ratio", z_["ratio"], 0); put(g_ + ".t.lo", z_["families"][0], 0); put(g_ + ".t.hi", z_["families"][1], 0); put(g_ + ".h.exact60", z_["h60"]); put(g_ + ".slower", np.floor(z_["slower"]), 0); assert abs(z_["full"] - N[g_ + ".h.full"]["raw"]) < .06
W_ = json.load(open("weights_run.json")); assert [round(x, 1) for x in W_["w1"]["rates"]] == [N["old.full." + k_]["raw"].__round__(1) for k_ in "war"]
for i_ in range(4): z_ = W_[f"w{i_}"]; [put(f"w{i_}.{k_}", y_) for k_, y_ in zip("war", z_["rates"])]; put(f"w{i_}.beyond", z_["beyond"], 0); put(f"w{i_}.relM", z_["relM"], 2); put(f"w{i_}.relacc", z_["relacc"])
[put(f"k{n_}", x_, 0) for n_, x_ in zip((40, 80, 120, 150), W_["k"])]; put("big.eq", W_["equal_big"]); put("again.eq", W_["equal_again"]); [put("big." + k_, x_) for k_, x_ in zip("war", W_["big"])]; [put("bigs." + k_, x_) for k_, x_ in zip("war", W_["small_same"])]; put("big.n", W_["divisions_big"], 0); [put("rhoaf" + k_, x_, 2) for k_, x_ in zip("123", W_["rho_af"][1:])]
B_ = json.load(open("forms_boot.json")); [put(f"{g_}.{m_}.d{k_}{e_}", x_) for g_, y_ in (("old", "old pairs"), ("new", "new detectors alone"), ("all", "all together")) for m_, z_ in (("trust", "trusted less full"), ("inf", "inferred less full")) for k_, q_ in zip("war", B_[y_][z_]) for e_, x_ in zip(("lo", "hi"), q_)]
X_ = FD["at"] >= 0; at_ = [abs(100 * (X_[:, 3][:, on] & y_[:, on]).sum() / y_[:, on].sum() - 100 * (X_[:, 1][:, on] & y_[:, on]).sum() / y_[:, on].sum()) for on in (kind == 0, kind == 2, kind >= 0) for y_ in (bad, good)]; print("at most one", np.round(at_, 2)); put("atmost", np.ceil(max(at_)), 0); A0_ = Q["at"] >= 0; [put(f"first.{g_}.{m_}", 100 * (A0_[:, j_][:, on] & bad[:, on]).sum() / bad[:, on].sum()) for g_, on in (("old", kind == 0), ("new", kind == 2)) for m_, j_ in (("trust", 1), ("inf", 2))]; put("truths", int(re.search(r"tried in the time not read (\d+) numerators changed 0", T("af/rule/build_all.txt"))[1]), 0); put("r22.M", [x for x in json.load(open("releases.json")) if x[0] == "2.1 to 2.2"][0][1])
G2 = json.load(open("agree.json")); B_x = B_["new against old"]
for m_, z_ in (("trust", "trusted less full"), ("inf", "inferred less full")):
    for k_, q_ in zip("war", B_x[z_]):
        for e_, x_ in zip(("lo", "hi"), q_): put(f"mix.{m_}.d{k_}{e_}", x_)
    for g_ in ("old", "new", "mix", "all"):
        for k_ in "war": put(f"{g_}.{m_}.d{k_}", N[f"{g_}.{m_}.{k_}"]["raw"] - N[f"{g_}.full.{k_}"]["raw"])
        q_ = G2[f"hours.{g_}.{m_}"]; assert abs(q_[0] - N[g_ + ".h.exact"]["raw"] + N[f"{g_}.h.{m_}"]["raw"]) < .06; put(f"{g_}.{m_}.dh", -q_[0]); put(f"{g_}.{m_}.dhlo", -q_[2]); put(f"{g_}.{m_}.dhhi", -q_[1]); put(f"{g_}.{m_}.hshare", q_[3], 0); q_ = G2[f"{g_}.close.{m_}"]; put(f"{g_}.{m_}.close", q_[2])
        j_ = 1 if m_ == "trust" else 2; o_ = dict(old=kind == 0, new=kind == 2, mix=kind == 1, all=kind >= 0)[g_]; e_, x_ = X_[:, 0][:, o_], X_[:, j_][:, o_]; put(f"{g_}.{m_}.yes", 100 * (e_ & x_).sum() / x_.sum()); put(f"{g_}.{m_}.no", 100 * (~e_ & ~x_).sum() / (~x_).sum())
for g_ in ("old", "new", "mix", "all"):
    q_ = G2["aftime." + g_]
    for k_, v_, d_ in (("n", q_["accepted"], 0), ("pairs", q_["pairs"], 0), ("med", q_["median"], 1), ("low", q_["low"], 1), ("lost", -q_["low"], 1), ("f5", q_["fall5"], 1), ("f10", q_["fall10"], 1), ("p5", q_["pairs5"], 0), ("good5", q_["good5"], 0)): put(f"{g_}.time.{k_}", v_, d_)
KN = np.load("known.npz"); a_, m_, p_, k_, e_, t_ = KN["acc"][0], KN["M"], KN["part"], KN["kind"], KN["eff"], KN["top"]; near = (m_ >= 1) & (m_ < 1.6); tr_ = near & np.array(["training" in x[2] for x in KN["pairs"]]); put("known.five.lo", 100 * t_[tr_].min(), 0); put("known.five.hi", 100 * t_[tr_].max(), 0); put("known.all26", (near & (k_ == 0)).sum(), 0); put("known.all44", near.sum(), 0); assert tr_.sum() == 4 and (p_[tr_] == 2).all()
for g_, on_ in (("old", k_ == 0), ("new", k_ == 2), ("all", k_ >= 0)):
    put(f"known.{g_}.w", a_[on_ & (m_ >= 1)].mean()); put(f"known.{g_}.r", a_[on_ & (m_ < .8)].mean())
    for nm_, q_ in [(f"m{i}", (m_ >= lo) & (m_ < hi)) for i, (lo, hi) in enumerate(((-99, .8), (.8, 1), (1, 1.1), (1.1, 1.3), (1.3, 1.6), (1.6, 3), (3, 1e9)))] + [(f"c{i}", near & (p_ == i)) for i in range(3)] + [("cf", near & (p_ > 0))] + [(f"e{i}", near & (e_ >= lo) & (e_ < hi)) for i, (lo, hi) in enumerate(((0, 15), (15, 30), (30, 999)))]:
        q_ = q_ & on_; put(f"known.{g_}.{nm_}.n", q_.sum(), 0); put(f"known.{g_}.{nm_}.a", a_[q_].mean() if q_.any() else "none"); put(f"known.{g_}.{nm_}.x", a_[q_].max() if q_.any() else "none")
put("known.nopat", KN["acc"][1][near & (k_ == 0) & (p_ == 0)].mean()); SE_ = json.load(open("seen.json")); put("known.rank", "−%.2f" % -SE_["rank 44 pairs"][1]); put("known.rank2", "−%.2f" % -SE_["rank without training"][1]); HW_ = json.load(open("hours_weight.json")); assert max(abs(HW_[c][z] - HW_["0.25"][z]) for c in ("0.05", "1.0", "4.0") for z in ("wrong", "right")) < .1 and all(HW_[c]["side"] == 0 for c in ("0.05", "1.0", "4.0")); put("hshort", HW_["hours"][0], 0); put("clipsec", N["old.slower"]["raw"] * 100 * 45 / 1440, 0)
for t_g, f_ in (("ar", "arousal"), ("re", "respiration")):
    q_ = json.load(open(f"sleep_diff_{f_}.json"))["differences"]; put(t_g + ".tdiff", N[t_g + ".trust.w"]["raw"] - N[t_g + ".full.w"]["raw"]); put(t_g + ".tdlo", q_[2][0]); put(t_g + ".tdhi", q_[2][1])
for k_, v_ in N.items():
    if v_["v"].startswith("-") and re.search(r"\.d[warh]|\.time\.|diff|dlo|dhi", k_): v_["v"] = "0.0" if v_["v"] == "-0.0" else "−" + v_["v"][1:]
json.dump(N, open("numbers.json", "w"), indent=0); print(len(N)); print({k: v["v"] for k, v in N.items()})
