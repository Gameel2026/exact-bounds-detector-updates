import sys; sys.path.insert(0, "STUDY/af/final"); from hours import *
if __name__ == "__main__":
    name, looks, cases = "final_reserve", LOOKS, 60; Z = np.load(AF + "final/%s.npz" % name); g = np.random.default_rng(31); K = np.sort(g.choice(len(Z["pairs"]), min(cases, len(Z["pairs"])), replace=False)); K = np.unique(np.r_[K, np.flatnonzero(Z["pairs"][:, 2] != "decision setting")]); top = max(looks)
    J = [(name, int(k), top, looks, 0) for k in K] + [(name, int(k), n, None, 0) for n in (10, 20, *looks) if n <= top for k in K] + [(name, int(k), top, None, 1) for k in K]; print("all", len(J), "pairs", len(K), flush=True); R = []; t = time.time()
    with Pool(3) as p:
        for r in p.imap_unordered(go, J[int(sys.argv[1]):int(sys.argv[2])][::-1]): R.append(r); len(R) % 10 == 0 and pd.DataFrame(R).to_csv(AF + "final/hours_mid.csv", index=False)
    pd.DataFrame(R).to_csv(AF + "final/hours_mid.csv", index=False); print("done", len(R), round(time.time() - t), "s")
