from unrated_added import *


def pair(s): a, b = (run(("neonates", b, N, 300 + s, 8, 400, "population")) for b, N in (((0, 0, 0), 0), (B1, 200))); return line(a[0], a[2]), line(b[0], b[2])


if __name__ == "__main__":
    np.seterr(all="ignore")
    with Pool(6) as p: R = np.array(p.map(pair, range(int(sys.argv[1])), chunksize=2))
    d = R[:, 1] - R[:, 0]; q = lambda x: [" [%.1f, %.1f]" % tuple(np.nanpercentile(x[:, j], [2.5, 97.5])) for j in range(3)]; print("new populations of neonates", len(R), "| order: wrong, of the accepted, right\nwithout", q(R[:, 0]), "\nwith 200 unrated", q(R[:, 1]), "\ndifference", q(d))
