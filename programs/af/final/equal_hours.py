import sys; sys.path[:0] = ["STUDY/af/final", "STUDY/af/test"]; from decide import *; import pandas as pd
def main():
    d = pd.read_csv(AF + "final/hours_all.csv"); Z = np.load(AF + "final/final_reserve_decide.npz"); f = d[d.kind == "fixed"].groupby("n"); print("full hours and partial hours at 0, 10, 20 s by number of patients, right acceptance of the patient layer")
    r = {}
    for n, e in f: t = Z["patients_%d" % n][0].sum(-1); r[n] = (e.full10.mean(), e.partial0.mean(), e.partial10.mean(), e.partial20.mean(), 100 * t[3] / t[4], 100 * t[0] / t[2]); print("   %3d patients: full %6.1f h, partial %5.1f / %5.1f / %5.1f h | right %.1f wrong %.1f" % (n, *r[n]))
    N = sorted(r); x = np.array([r[n] for n in N])
    for H in (5, 10, 20, 30, 40):
        q = lambda c: np.interp(H, x[:, c], x[:, 4], left=np.nan, right=x[-1, 4]); print("   with %2d expert hours: right acceptance full rating %.1f, partial rating %.1f (10 s), %.1f (20 s)" % (H, q(0), q(2), q(3)))
main()
