"""Numerical checks for "Atoms with zeros generate the circulant completely positive cone".
For random real symmetric circulants H of orders 6, 7, 8, 9 (floating point):
 (A) max of x^T H x over the simplex from the stationary points of all 2^d - 1 faces (bordered systems);
 (B) the same maximum from the uniform vector, the faces with at most d - 2 vertices and, for even d, the alternating
     vector (Theorem 1.1); A and B must agree;
 (C) the smallest face achieving the maximum has at most d - n_+(H) vertices when n_+(H) >= 2, and for even d with
     n_+(H) = 1 the alternating vector attains the maximum (Lemma 2.3);
 (D) on the first 30 matrices of each order, a 4-start local search never beats A;
 (E) d = 7: the 15 orbit types of supports of size <= 5; the formula of Theorem 1.2(1) on the 15 representatives
     against A; the copositivity test of Theorem 1.2(2) against the exhaustive minimum.
usage: python3 replay.py TRIALS SEED"""
import itertools, sys
import numpy as np
from scipy.optimize import minimize


def circ(c):
    d = len(c)
    return np.array([[c[(j - i) % d] for j in range(d)] for i in range(d)])


def face_value(H, S):
    s = len(S)
    B = np.zeros((s + 1, s + 1))
    B[:s, :s] = H[np.ix_(S, S)]
    B[:s, s] = -1
    B[s, :s] = 1
    if abs(np.linalg.det(B)) < 1e-10 * max(1.0, np.abs(B).max()) ** (s + 1):
        return None
    rhs = np.zeros(s + 1); rhs[s] = 1
    sol = np.linalg.solve(B, rhs)
    return float(sol[s]) if np.all(sol[:s] >= -1e-12) else None


def best(H, supports, extra=()):
    vals = [(float(np.sum(H)) / len(H) ** 2, len(H))] + [(float(x @ H @ x), len(H)) for x in extra]
    for S in supports:
        v = face_value(H, list(S))
        if v is not None:
            vals.append((v, len(S)))
    top = max(v for v, _ in vals)
    return top, min(k for v, k in vals if v >= top - 1e-9)


def all_supports(d, kmax):
    return [S for k in range(1, kmax + 1) for S in itertools.combinations(range(d), k)]


def orbit_reps(d, kmax):
    seen, reps = set(), []
    for S in all_supports(d, kmax):
        if S in seen:
            continue
        orb = {tuple(sorted((sg * i + r) % d for i in S)) for r in range(d) for sg in (1, -1)}
        seen |= orb; reps.append(S)
    return reps


def copositive_by_test(H, reps):
    if np.sum(H) < 0:
        return False
    for S in reps:
        M = H[np.ix_(S, S)]
        if abs(np.linalg.det(M)) < 1e-12:
            continue
        y = np.linalg.solve(M, np.ones(len(S)))
        if np.all(y < 0):
            return False
    return True


if __name__ == "__main__":
    T, seed = int(sys.argv[1]), int(sys.argv[2])
    rng = np.random.default_rng(seed)
    reps7 = orbit_reps(7, 5)
    sizes = [len(S) for S in reps7]
    print("d=7 orbit types of supports of size <= 5:", {k: sizes.count(k) for k in range(1, 6)}, "total", len(reps7),
          "; all sizes:", len(orbit_reps(7, 7)), flush=True)
    for d in (6, 7, 8, 9):
        full_s, restr_s = all_supports(d, d), all_supports(d, d - 2)
        alt = [np.array([2.0 / d if j % 2 == 0 else 0.0 for j in range(d)])] if d % 2 == 0 else []
        bad = badc = badopt = bad15 = badcop = badalt = 0
        hist = {}
        for t in range(T):
            half = rng.normal(size=d // 2 + 1)
            H = circ([half[min(j, d - j)] for j in range(d)])
            full, kface = best(H, full_s)
            restr, _ = best(H, restr_s, alt)
            P = np.eye(d) - np.ones((d, d)) / d
            npos = int(np.sum(np.linalg.eigvalsh(P @ H @ P) > 1e-9))
            hist[npos] = hist.get(npos, 0) + 1
            bad += abs(full - restr) > 1e-8
            badc += npos >= 2 and kface > d - npos
            if npos == 1:
                badalt += abs(float(alt[0] @ H @ alt[0]) - full) > 1e-8
            if t < 30:
                f = lambda z: -(np.abs(z) / np.abs(z).sum()) @ H @ (np.abs(z) / np.abs(z).sum())
                lo = max(-minimize(f, rng.random(d) + 0.01, method="Nelder-Mead",
                                   options={"maxiter": 4000}).fun for _ in range(4))
                badopt += lo > full + 1e-7
            if d == 7:
                v15, _ = best(H, reps7)
                bad15 += abs(v15 - full) > 1e-8
                mn, _ = best(-H, full_s)
                cop_exhaustive = -mn >= -1e-10
                badcop += copositive_by_test(H, reps7) != cop_exhaustive
        line = (f"d={d}: trials {T}, restricted != exhaustive {bad}, smallest face > d-n_+ {badc}, "
                f"local search beat exhaustive {badopt}, n_+ histogram {dict(sorted(hist.items()))}")
        if d % 2 == 0:
            line += f", n_+ = 1 and alternating vector not maximal {badalt}"
        if d == 7:
            line += f", 15-type formula != exhaustive {bad15}, copositivity test != exhaustive {badcop}"
        print(line, flush=True)
