from run import *; import rules as RU; from rules import tests
NAMES = ("full rating", "shared output trusted", "shared output inferred", "shared output inferred, half the share", "shared output inferred, double the share", "rule, abandoning", "rule, no abandoning"); WH = (0, 5, 6, 7, 8, 1, 2)
def one(s):
    Z = load("all"); A, h, d = Z["A"], Z["h"], Z["d"]; X = np.load(AF + "final/final_reserve.npz")["X"]; old = sets(Z["pairs"])["old pairs"]; Ao, do = A[old], d[old]; g = np.random.default_rng([2027, s]); out = []; cap = []; orig = RU.draws
    def draw(n, D, g_): c = orig(n, D, g_); cap.append(c); return c
    RU.draws = draw
    for _ in range(80):
        p = g.permutation(np.arange(329)); cap.clear(); o = tests(Ao, X, h, do, MAR, p[:150], p[150:], g, LOOKS, slopes=SLOPES, only=True); Ds = tuple(cap[2 * i].astype(np.float32) for i in range(4)); assert [len(c[0]) for c in Ds] == list(LOOKS); tests(Ao, X, h, do, MAR, p[:150], p[150:], g, (10, 20), slopes=SLOPES, only=True)
        at, H, AH = decide(Z, p, Ds, WH); same = ((at[0][old] >= 0) == o["look"]).all(); r = p[150:]; out.append((at.astype(np.int8), H.astype(np.float32), comp(A[:, r], h[r], d[:, r], MAR).max(-1), same))
    RU.draws = orig; return out
if __name__ == "__main__":
    np.seterr(all="ignore"); t = time.time()
    with Pool(6) as p: R = [x for r in p.map(one, range(6), chunksize=1) for x in r]
    Z = load("all"); Mall = comp(Z["A"], Z["h"], Z["d"], MAR).max(-1); at, H, M = (np.stack([r[j] for r in R]) for j in range(3)); np.savez_compressed(RULE + "final/first_run.npz", at=at, H=H, M=M, Mall=Mall, methods=NAMES, pairs=Z["pairs"]); print("divisions", len(R), "equal to the frozen verdicts in all", all(r[3] for r in R), round(time.time() - t), "s")
