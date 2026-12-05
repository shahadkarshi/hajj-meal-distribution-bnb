"""
optimizer.py
============
Contains:
  - SimplexLP   : a from-scratch LP solver (two-phase simplex method)
  - branch_and_bound : integer programming via B&B on top of SimplexLP
  - helper utilities

AI382 – Hajj Optimization Project  |  Variant B2 – Unbalanced Supply
Team implementation – no external solver libraries used.
"""

import numpy as np
import copy

# ─────────────────────────────────────────────────────────────
#  LOW-LEVEL SIMPLEX (Two-Phase, handles both = and <= constraints)
# ─────────────────────────────────────────────────────────────

LARGE = 1e9   # "Big-M" constant (not used here – we use two-phase)
EPS   = 1e-9  # numerical tolerance

class LPResult:
    """Lightweight result object returned by the simplex solver."""
    def __init__(self, status, obj, x, n_vars):
        self.status  = status   # 'optimal' | 'infeasible' | 'unbounded'
        self.obj     = obj      # objective value (minimisation)
        self.x       = x        # solution vector (length = n_vars original)
        self.n_vars  = n_vars


def _pivot(tableau, row, col):
    """In-place pivot on tableau[row][col]."""
    tableau[row] /= tableau[row, col]
    for i in range(len(tableau)):
        if i != row:
            tableau[i] -= tableau[i, col] * tableau[row]


def _simplex_phase(tableau, basis, n_cols):
    """
    Run the simplex method on *tableau* until optimality or unboundedness.
    Returns 'optimal' or 'unbounded'.
    tableau shape: (m+1) × n_cols   (last row = objective, last col = RHS)
    basis: list of length m (basis variable indices, 0-based)
    """
    m = len(basis)
    rhs_col = n_cols - 1

    while True:
        # --- choose entering variable (most negative reduced cost) ---
        obj_row = tableau[-1, :-1]
        col = int(np.argmin(obj_row))
        if obj_row[col] >= -EPS:
            return 'optimal'   # no improving direction

        # --- minimum ratio test ---
        ratios = []
        for i in range(m):
            if tableau[i, col] > EPS:
                ratios.append(tableau[i, rhs_col] / tableau[i, col])
            else:
                ratios.append(np.inf)

        row = int(np.argmin(ratios))
        if ratios[row] == np.inf:
            return 'unbounded'

        _pivot(tableau, row, col)
        basis[row] = col

    return 'optimal'


def solve_lp(c, A_eq, b_eq, A_ub, b_ub, bounds, n_orig):
    """
    Minimise  c @ x
    subject to  A_eq @ x  == b_eq
                A_ub @ x  <= b_ub
                lb <= x <= ub   (bounds: list of (lb, ub) per variable)

    Returns LPResult.
    Uses two-phase simplex so it correctly identifies infeasibility.
    Variables are assumed >= 0 (lb=0) unless stated otherwise.

    Implementation notes
    --------------------
    * Equality constraints  →  add artificial variable (phase 1 removes it)
    * Inequality  <=        →  add slack variable (no artificial needed)
    * Upper-bound constraints on variables are handled by converting
      x_i <= u_i  into a slack s_i = u_i - x_i >= 0.
    """

    c       = np.array(c,     dtype=float)
    A_eq    = np.array(A_eq,  dtype=float) if len(A_eq) > 0 else np.zeros((0, len(c)))
    b_eq    = np.array(b_eq,  dtype=float) if len(b_eq) > 0 else np.zeros(0)
    A_ub    = np.array(A_ub,  dtype=float) if len(A_ub) > 0 else np.zeros((0, len(c)))
    b_ub    = np.array(b_ub,  dtype=float) if len(b_ub) > 0 else np.zeros(0)

    n   = len(c)          # number of structural variables
    m_e = len(b_eq)       # equality rows
    m_i = len(b_ub)       # inequality rows
    m   = m_e + m_i       # total constraint rows

    # ── build combined constraint matrix ──────────────────────
    # columns: [x (n)] [slacks for ≤ (m_i)] [artificials for = (m_e)]
    n_slack = m_i
    n_art   = m_e
    N = n + n_slack + n_art

    # RHS must be non-negative (flip rows if needed)
    full_A = np.zeros((m, N))
    full_b = np.zeros(m)

    # equality rows (top m_e rows)
    for i in range(m_e):
        row_A = A_eq[i]
        rhs   = b_eq[i]
        if rhs < 0:
            row_A = -row_A
            rhs   = -rhs
        full_A[i, :n]                     = row_A
        full_A[i, n + n_slack + i]        = 1.0   # artificial
        full_b[i]                         = rhs

    # inequality rows (bottom m_i rows)
    for i in range(m_i):
        row_A = A_ub[i]
        rhs   = b_ub[i]
        if rhs < 0:
            row_A = -row_A
            rhs   = -rhs
            # >= becomes <= after flip, add slack with -1... 
            # Actually multiply both sides by -1: -A x <= -b → add slack
            full_A[m_e + i, :n]               = row_A
            full_A[m_e + i, n + i]            = 1.0
        else:
            full_A[m_e + i, :n]               = row_A
            full_A[m_e + i, n + i]            = 1.0
        full_b[m_e + i] = abs(rhs)

    # ── Phase 1 : minimise sum of artificials ─────────────────
    if n_art > 0:
        # objective for phase 1
        c1 = np.zeros(N)
        c1[n + n_slack:] = 1.0       # minimise sum of artificials

        # Build basis of length m: equality rows use artificials, inequality rows use slacks
        basis = [0] * m
        for i in range(m_e):
            basis[i] = n + n_slack + i    # artificial for equality row i
        for i in range(m_i):
            basis[m_e + i] = n + i        # slack for inequality row i

        tab1 = np.zeros((m + 1, N + 1))
        tab1[:m, :N] = full_A
        tab1[:m,  N] = full_b
        tab1[ m, :N] = c1

        # make objective row canonical w.r.t. current basis
        for i, bv in enumerate(basis):
            tab1[m] -= tab1[m, bv] * tab1[i]

        status1 = _simplex_phase(tab1, basis, N + 1)

        if -tab1[m, N] > EPS:          # phase-1 min > 0 → infeasible
            return LPResult('infeasible', None, None, n_orig)

        # Remove artificial columns from basis if possible
        for i in range(m_e):
            art_col = n + n_slack + i
            if basis[i] == art_col:
                # try to pivot it out
                row = tab1[i, :n + n_slack]
                eligible = [j for j in range(n + n_slack) if abs(row[j]) > EPS]
                if eligible:
                    _pivot(tab1, i, eligible[0])
                    basis[i] = eligible[0]

        # Build phase-2 tableau (drop artificial columns)
        keep = list(range(n + n_slack)) + [N]
        tab2 = tab1[:m, keep].copy()
        tab2 = np.vstack([tab2, np.zeros((1, len(keep)))])

        # set phase-2 objective
        c2 = np.zeros(n + n_slack)
        c2[:n] = c
        tab2[m, :-1] = c2
        for i, bv in enumerate(basis):
            if bv < n + n_slack:
                tab2[m] -= tab2[m, bv] * tab2[i]

        status2 = _simplex_phase(tab2, basis, len(keep))
        if status2 == 'unbounded':
            return LPResult('unbounded', None, None, n_orig)

        # extract solution
        x_full = np.zeros(n + n_slack)
        for i, bv in enumerate(basis):
            if bv < n + n_slack:
                x_full[bv] = tab2[i, -1]

        obj = tab2[m, -1]          # objective value (note sign)
        # The objective was minimised, tab row stores negative of obj
        # Actually our canonical form stores reduced costs, RHS = obj
        obj = -tab2[m, -1]

        return LPResult('optimal', obj, x_full[:n], n_orig)

    else:
        # No equality constraints – pure inequality / slack formulation
        basis = list(range(n, n + n_slack))
        tab = np.zeros((m + 1, N + 1))
        tab[:m, :N] = full_A
        tab[:m,  N] = full_b
        c2 = np.zeros(N)
        c2[:n] = c
        tab[m, :N] = c2
        for i, bv in enumerate(basis):
            tab[m] -= tab[m, bv] * tab[i]

        status = _simplex_phase(tab, basis, N + 1)
        if status == 'unbounded':
            return LPResult('unbounded', None, None, n_orig)

        x_full = np.zeros(N)
        for i, bv in enumerate(basis):
            x_full[bv] = tab[i, -1]

        obj = -tab[m, -1]
        return LPResult('optimal', obj, x_full[:n], n_orig)


# ─────────────────────────────────────────────────────────────
#  PROBLEM-SPECIFIC LP BUILDER  (Variant B2)
# ─────────────────────────────────────────────────────────────

def build_and_solve_lp(cost, supply, demand,
                       extra_ub=None, extra_lb=None,
                       base_ub_rows=None):
    """
    Build and solve the transportation LP.

    Lower bounds are handled via variable substitution:
        x[k] = x'[k] + lb[k],  x'[k] >= 0
    which keeps all RHS values non-negative and avoids sign errors.
    """
    n_k = len(supply)
    n_c = len(demand)
    n   = n_k * n_c

    # ── Collect lower bounds (default 0) ──────────────────────
    lb = np.zeros(n)
    if extra_lb:
        for idx, lbv in extra_lb.items():
            lb[idx] = float(lbv)

    # ── Substitute x[k] = x'[k] + lb[k] ─────────────────────
    # Objective: c'[k] = c[k]  (shift adds constant c @ lb, ignored for opt)
    c_orig = cost.flatten()
    c = c_orig.tolist()
    obj_shift = float(np.dot(c_orig, lb))   # constant offset for final obj

    # ── Equality constraints: demand satisfaction ─────────────
    # sum_i x'[i,j] = demand[j] - sum_i lb[i,j]
    A_eq, b_eq = [], []
    for j in range(n_c):
        row = [0.0] * n
        rhs = float(demand[j])
        for i in range(n_k):
            k = i * n_c + j
            row[k] = 1.0
            rhs   -= lb[k]
        A_eq.append(row)
        b_eq.append(rhs)

    # ── Inequality constraints: supply limits ─────────────────
    # sum_j x'[i,j] <= supply[i] - sum_j lb[i,j]
    A_ub, b_ub = [], []
    for i in range(n_k):
        row = [0.0] * n
        rhs = float(supply[i])
        for j in range(n_c):
            k = i * n_c + j
            row[k] = 1.0
            rhs   -= lb[k]
        A_ub.append(row)
        b_ub.append(rhs)

    # ── Permanent extra constraints (break TU) ────────────────
    if base_ub_rows:
        for coeffs, rhs in base_ub_rows:
            adj_rhs = float(rhs) - float(np.dot(coeffs, lb))
            A_ub.append(list(coeffs))
            b_ub.append(adj_rhs)

    # ── Upper-bound branching constraints ─────────────────────
    if extra_ub:
        for idx, ubv in extra_ub.items():
            row = [0.0] * n
            row[idx] = 1.0
            # x'[idx] = x[idx] - lb[idx] <= ubv - lb[idx]
            A_ub.append(row)
            b_ub.append(float(ubv) - lb[idx])

    result = solve_lp(c, A_eq, b_eq, A_ub, b_ub, [(0, None)] * n, n)

    # ── Un-shift solution ─────────────────────────────────────
    if result.status == 'optimal' and result.x is not None:
        result.x   = result.x + lb
        result.obj = result.obj + obj_shift

    return result


# ─────────────────────────────────────────────────────────────
#  BRANCH AND BOUND
# ─────────────────────────────────────────────────────────────

class BnBNode:
    """Represents a node in the Branch-and-Bound tree."""
    _id_counter = 0

    def __init__(self, extra_ub=None, extra_lb=None, parent_id=None, branch_desc="root"):
        BnBNode._id_counter += 1
        self.node_id     = BnBNode._id_counter
        self.extra_ub    = extra_ub or {}
        self.extra_lb    = extra_lb or {}
        self.parent_id   = parent_id
        self.branch_desc = branch_desc
        self.status      = None   # filled after solving
        self.obj         = None
        self.x           = None
        self.pruned_why  = None   # 'infeasible' | 'bound' | None (= explored)


def is_integer(x, tol=1e-5):
    """Return True if all values in x are (close to) integers."""
    return all(abs(v - round(v)) < tol for v in x)


def first_fractional(x, tol=1e-5):
    """Return index of first fractional variable, or -1 if all integer."""
    for i, v in enumerate(x):
        if abs(v - round(v)) >= tol:
            return i
    return -1


def branch_and_bound(cost, supply, demand, verbose=True, base_ub_rows=None):
    """
    Solve the IP transportation problem via Branch and Bound.

    Returns
    -------
    best_obj   : float  – optimal integer objective
    best_x     : ndarray – optimal solution
    tree_log   : list of BnBNode – all nodes explored (for report / plot)
    """
    BnBNode._id_counter = 0          # reset counter for clean output

    best_obj   = np.inf
    best_x     = None
    tree_log   = []
    # stack-based DFS
    stack      = [BnBNode()]

    if verbose:
        print("\n" + "="*60)
        print("  BRANCH AND BOUND  –  Variant B2")
        print("="*60)

    while stack:
        node = stack.pop()

        result = build_and_solve_lp(cost, supply, demand,
                                    extra_ub=node.extra_ub,
                                    extra_lb=node.extra_lb,
                                    base_ub_rows=base_ub_rows)
        node.status = result.status

        if result.status == 'infeasible':
            node.pruned_why = 'infeasible'
            tree_log.append(node)
            if verbose:
                print(f"  Node {node.node_id:>3}  [{node.branch_desc}]  → INFEASIBLE  (pruned)")
            continue

        node.obj = result.obj
        node.x   = result.x

        # Prune by bound
        if result.obj >= best_obj - EPS:
            node.pruned_why = 'bound'
            tree_log.append(node)
            if verbose:
                print(f"  Node {node.node_id:>3}  [{node.branch_desc}]  "
                      f"LP={result.obj:.2f}  → PRUNED (bound ≥ {best_obj:.2f})")
            continue

        # Integer feasible?
        if is_integer(result.x):
            if result.obj < best_obj:
                best_obj = result.obj
                best_x   = result.x.copy()
            node.pruned_why = None
            tree_log.append(node)
            if verbose:
                print(f"  Node {node.node_id:>3}  [{node.branch_desc}]  "
                      f"LP={result.obj:.2f}  → INTEGER FEASIBLE  *** NEW BEST = {best_obj:.2f} ***")
            continue

        # Branch on first fractional variable
        frac_idx = first_fractional(result.x)
        frac_val = result.x[frac_idx]
        floor_v  = int(np.floor(frac_val))
        ceil_v   = int(np.ceil(frac_val))

        tree_log.append(node)
        if verbose:
            print(f"  Node {node.node_id:>3}  [{node.branch_desc}]  "
                  f"LP={result.obj:.2f}  x[{frac_idx}]={frac_val:.4f}  → BRANCH")

        # Child 1: x[frac_idx] <= floor
        ub1 = dict(node.extra_ub)
        ub1[frac_idx] = floor_v
        child1 = BnBNode(extra_ub=ub1,
                         extra_lb=dict(node.extra_lb),
                         parent_id=node.node_id,
                         branch_desc=f"x[{frac_idx}]≤{floor_v}")

        # Child 2: x[frac_idx] >= ceil
        lb2 = dict(node.extra_lb)
        lb2[frac_idx] = ceil_v
        child2 = BnBNode(extra_ub=dict(node.extra_ub),
                         extra_lb=lb2,
                         parent_id=node.node_id,
                         branch_desc=f"x[{frac_idx}]≥{ceil_v}")

        # Push ceil first so floor is explored first (DFS left-first)
        stack.append(child2)
        stack.append(child1)

    if verbose:
        print("\n" + "-"*60)
        print(f"  OPTIMAL INTEGER OBJECTIVE : {best_obj:.2f} SAR")
        print(f"  NODES EXPLORED            : {len(tree_log)}")
        print("-"*60 + "\n")

    return best_obj, best_x, tree_log
