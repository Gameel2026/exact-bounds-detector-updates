import sys; sys.path[:0] = ["STUDY/af/final", "STUDY/af/test"]; from base import *; from rules import comp; import collections
Z = np.load(AF + "final/%s.npz" % sys.argv[1]); C = Z["pairs"][:, 2]
for f in (1., .5, 2.):
    M = comp(Z["A"], Z["h"], Z["d"], MAR * f).max(-1); print("margins x", f, "| pairs", len(M), "below 0.8", (M < .8).sum(), "from 0.8 to 1", ((M >= .8) & (M < 1)).sum(), "unacceptable", (M >= 1).sum(), "| from 0.8 to 1.6:", ((M >= .8) & (M <= 1.6)).sum(), dict(collections.Counter(C[(M >= .8) & (M <= 1.6)])))
