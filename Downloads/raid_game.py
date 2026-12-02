"""
Raid on high-profile military combatants, played on a graph G.

The defender defends a node j, which protects its closed neighbourhood N[j];
the attacker attacks a node i. The attacker scores -1 if node i is defended
and +1 otherwise (zero-sum).

With M = A + I (A = adjacency matrix), Theorem 1 says the equilibrium comes
from the two linear programs
    attacker:  maximise sum_i x_i  s.t.  M x <= 1, x >= 0
    defender:  minimise sum_i y_i  s.t.  M y >= 1, y >= 0
which have a common optimal value gamma_f (the fractional domination number).
Then
    p = x' / gamma_f   is a max-min strategy for the attacker,
    q = y' / gamma_f   is a min-max strategy for the defender,
    v = 1 - 2/gamma_f  is the value of the game to the attacker.

Both LPs are solved with the HiGHS interior-point method (method="highs-ipm"),
which by default finishes with a crossover step to an exact vertex solution.
"""
import time

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

TOL = 1e-6  # matches the HiGHS default feasibility tolerance (about 1e-7)


def solve_raid_game(A, method="highs-ipm", tol=TOL):
    """Solve the raid game on the graph with n x n symmetric 0/1 adjacency matrix A.

    Returns a dict with gamma_f, the value v to the attacker, the strategies
    p (attacker) and q (defender), the raw LP solutions x and y, and solver
    iteration counts.
    """
    A = sp.csr_matrix(A, dtype=float)
    n = A.shape[0]
    M = A + sp.identity(n, format="csr")    # M = A + I, sparse: n + 2m nonzeros
    ones = np.ones(n)

    # Attacker's LP: maximise sum x  <=>  minimise -sum x,  s.t.  M x <= 1, x >= 0.
    att = linprog(c=-ones, A_ub=M, b_ub=ones, bounds=(0, None), method=method)
    # Defender's LP: minimise sum y,  s.t.  M y >= 1  written as  -M y <= -1,  y >= 0.
    dfd = linprog(c=ones, A_ub=-M, b_ub=-ones, bounds=(0, None), method=method)
    if att.status != 0 or dfd.status != 0:
        raise RuntimeError(f"LP failed: {att.message} / {dfd.message}")

    x, y = att.x, dfd.x

    # Certificate of optimality (Theorem 1(i)): both feasible, equal objectives.
    assert (M @ x <= 1 + tol).all(), "x infeasible: M x <= 1 violated"
    assert (M @ y >= 1 - tol).all(), "y infeasible: M y >= 1 violated"
    assert abs(x.sum() - y.sum()) < tol * max(1.0, y.sum()), "optimal values differ"

    gamma_f = y.sum()
    return {
        "gamma_f": gamma_f,
        "v": 1 - 2 / gamma_f,            # value of the game to the attacker
        "p": x / gamma_f,                # attacker's max-min strategy
        "q": y / gamma_f,                # defender's min-max strategy
        "x": x,
        "y": y,
        "iterations": (att.nit, dfd.nit),
    }


def check_strategies(A, p, q, gamma_f, tol=TOL):
    """Check directly that p and q guarantee the value (Theorem 1(iii)).

    Attacker playing p: whichever node the defender picks, the attack is
    defended with probability (M p)_j <= 1/gamma_f.
    Defender playing q: whichever node is attacked, it is defended with
    probability (M q)_i >= 1/gamma_f.
    """
    M = sp.csr_matrix(A, dtype=float) + sp.identity(A.shape[0], format="csr")
    t = 1 / gamma_f
    assert abs(p.sum() - 1) < tol and (p >= -tol).all(), "p is not a distribution"
    assert abs(q.sum() - 1) < tol and (q >= -tol).all(), "q is not a distribution"
    assert ((M @ p) <= t + tol).all(), "p does not guarantee the value"
    assert ((M @ q) >= t - tol).all(), "q does not guarantee the value"


if __name__ == "__main__":
    import networkx as nx

    # ---- 1. Test cases with known answers ---------------------------------
    # (name, graph, expected gamma_f, reason)
    tests = [
        ("Path P4", nx.path_graph(4), 2.0, "hand-checked certificate"),
        ("Cycle C5", nx.cycle_graph(5), 5 / 3, "2-regular: n/(k+1)"),
        ("Star K_{1,4}", nx.star_graph(4), 1.0, "defending the centre covers all"),
        ("Petersen graph", nx.petersen_graph(), 10 / 4, "3-regular: n/(k+1)"),
    ]

    print("Test cases with known answers")
    print("-" * 60)
    for name, G, expected, reason in tests:
        A = nx.to_scipy_sparse_array(G)
        r = solve_raid_game(A)
        check_strategies(A, r["p"], r["q"], r["gamma_f"])
        assert abs(r["gamma_f"] - expected) < TOL, (
            f"{name}: got gamma_f = {r['gamma_f']}, expected {expected}")
        print(f"{name:<16} gamma_f = {r['gamma_f']:.4f}  (expected {expected:.4f}, {reason})")
        print(f"{'':<16} value to attacker v = 1 - 2/gamma_f = {r['v']:+.4f}")
        print(f"{'':<16} attacker p = {np.round(r['p'], 3) + 0.0}")
        print(f"{'':<16} defender q = {np.round(r['q'], 3) + 0.0}")
    print("All test cases passed.\n")
