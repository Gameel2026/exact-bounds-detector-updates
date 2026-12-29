import sys, time
from multiprocessing import Pool
from arm import *
tag = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in SETS else "limb"; MARGIN = dict(limb=(5, 2, 2 * 6.6 / 60), arousal=(5, 2, 2 * 19.5 / 60), respiration=(5, 2, 2 * 42.4 / 60), freezing=(5, 2, 2.))[tag]


def pairs(V):
    base = {"WASM 2016": "WASM 2016 rule", "Stanford": "S6 as published 2014", "program": "program"}; S = [v for v in V if v[0] == "S" and v[1].isdigit()]; P = list(zip(S[:-1], S[1:])); P += [("WASM 2006 rule", "WASM 2016 rule"), ("WASM 2016 rule", "WASM 2016, no shape rule"), ("WASM, code", "WASM 2006 rule"), ("Tauchmann", "WASM 2006 rule"), ("program", "WASM 2016 rule"), ("program", "S6 as published 2014"), ("program", "Tauchmann"), ("S6 as published 2014", "WASM 2016 rule"), ("Ferri", "S6 as published 2014"), ("WASM 2006 rule", "program"), ("Tauchmann", "program")]
    new = [q for q in (("release 0.2.2", "release 0.23.0"), ("release 0.23.0", "release 0.27.3, offset_aasm"), ("program", "release 0.23.0"), ("release 0.23.0", "WASM 2016 rule"), ("WASM 2006 rule", "release 0.23.0"), ("S6 as published 2014", "release 0.27.3, offset_aasm")) if q[0] in V and q[1] in V]
    return P + [(base[v.split(",")[0]], v) for v in V if "," in v and v.split(",")[0] in base and v not in ("WASM 2016, no shape rule",)] + new


def init(): global D, P; D = Data(tag); P = pairs(D.V)


def job(q): who, need = q; A = D.against(majority(D.E, who, need)); return [D.change(A, a, b, MARGIN) for a, b in P]


if __name__ == "__main__":
    t = time.time(); init(); A = D.against(majority(D.E, range(12), 7)); R = []
    for a, b in P: m, c, f, h, L, K, F, T = D.change(A, a, b, MARGIN, True); R.append(dict(old=a, new=b, M=m, lost=c, false=f, minutes=h, **{f"r{i+1}": round(max(100 * L[i] / max(K[i], 1) / MARGIN[0], F[i] / D.h[i] / MARGIN[1]), 1) for i in range(5)}))
    R = pd.DataFrame(R); print(R.sort_values("M").round(2).to_string()); J = [((k,), 1) for k in range(12)] + [(c, 2) for c in TRIPLES] + [(tuple(j for j in range(12) if j not in c), 5) for c in TRIPLES] + [(range(12), 7)]
    with Pool(5, init) as p: X = np.array(p.map(job, J, chunksize=8))
    np.savez_compressed(f"{HERE}/{tag}_measure.npz", X=X, old=[a for a, _ in P], new=[b for _, b in P]); print(X.shape, round(time.time() - t), "s")
