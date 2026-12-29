from run import *; from rules import tests
def one(s):
    Z = load("old"); A, X, h, d = Z["A"], Z["X"], Z["h"], Z["d"]; g = np.random.default_rng([5, s]); p = g.permutation(329); s0 = int(g.integers(1 << 30)); o = tests(A, X, h, d, MAR, p[:150], p[150:], np.random.default_rng(s0), LOOKS, slopes=SLOPES, only=True); g2 = np.random.default_rng(s0); Ds = []
    for n in LOOKS: Ds.append(draws(n, 1000, g2).astype(np.float32)); draws(329 - n, 1000, g2)
    at, H, AH = decide(Z, p, tuple(Ds), (0, 2)); return (o["look"] != (at[0] >= 0)).sum(), (o["look"] & (o["first"] != at[0])).sum(), (at[0] != at[1]).sum(), o["look"].size
if __name__ == "__main__":
    with Pool(2) as p: print("verdicts that differ from the frozen program, look that differs, look of the rule without abandoning that differs from the full rating, cases", np.sum(p.map(one, range(20)), 0))
