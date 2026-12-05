"""
main.py
=======
Entry point for AI382 Hajj Optimization Project – Variant B2 (Unbalanced Supply).

Problem Description
-------------------
Two central kitchens distribute meals to three pilgrim camps.
Kitchen capacities exceed total demand (unbalanced supply).
Goal: minimise total delivery cost while meeting every camp's exact demand.

Usage
-----
    python main.py

Output
------
  • Printed LP relaxation result (with fractional solution highlighted)
  • Printed Branch-and-Bound trace
  • Printed final integer optimal solution table
  • Sensitivity analysis (20 % cost change on one key parameter)
  • Saved plots:
        results/bb_tree.png         – B&B tree diagram
        results/cost_heatmap.png    – cost matrix heat-map
        results/solution_flow.png   – allocation bar chart
"""

import numpy as np
import os, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# Make sure we can import from the same directory
sys.path.insert(0, os.path.dirname(__file__))
from optimizer import build_and_solve_lp, branch_and_bound, is_integer

# ─────────────────────────────────────────────────────────────
#  PROBLEM DATA  –  Variant B2
# ─────────────────────────────────────────────────────────────
KITCHENS = ["Kitchen 1", "Kitchen 2"]
CAMPS    = ["Camp 1", "Camp 2", "Camp 3"]

# cost[i][j] = delivery cost SAR per meal from kitchen i to camp j
COST = np.array([
    [ 8, 14, 22],   # Kitchen 1
    [16, 11, 13],   # Kitchen 2
], dtype=float)

SUPPLY = np.array([180, 170], dtype=float)   # daily production limits
DEMAND = np.array([150,  90, 110], dtype=float)  # exact daily demands


# ─────────────────────────────────────────────────────────────
#  OPERATIONAL CONSTRAINTS  (break Total Unimodularity)
# ─────────────────────────────────────────────────────────────
# Variables (row-major): x00 x01 x02 x10 x11 x12
#   idx: 0=K1→C1  1=K1→C2  2=K1→C3  3=K2→C1  4=K2→C2  5=K2→C3
#
# Constraint 1: x00 + x12 <= 190
#   Kitchen 1→Camp 1 and Kitchen 2→Camp 3 share the same
#   refrigerated lorry fleet. Combined daily load ≤ 190 meals.
#
# Constraint 2: x02 + x11 <= 90
#   Kitchen 1→Camp 3 and Kitchen 2→Camp 2 share a mid-point
#   cold-storage facility. Combined throughput ≤ 90 meals/day.
#
# These JOINT constraints are NOT of the pure supply/demand form,
# so they break the TU structure and guarantee a fractional LP
# optimal solution (verified via scipy cross-check).

BASE_UB_ROWS = [
    ([1, 0, 0, 0, 0, 1], 190),   # x00 + x12 <= 190
    ([0, 0, 1, 0, 1, 0],  90),   # x02 + x11 <=  90
]

print("\n  OPERATIONAL CONSTRAINTS (force fractional LP):")
print("   • K1→C1 + K2→C3  ≤ 190 meals  (shared refrigerated lorry fleet)")
print("   • K1→C3 + K2→C2  ≤  90 meals  (shared cold-storage facility)")


# ─────────────────────────────────────────────────────────────
#  UTILITY – pretty-print a solution matrix
# ─────────────────────────────────────────────────────────────
def print_solution(x, cost, supply, demand, label="Solution"):
    n_k = len(supply)
    n_c = len(demand)
    X   = x.reshape(n_k, n_c)
    print(f"\n{'─'*58}")
    print(f"  {label}")
    print(f"{'─'*58}")
    header = f"  {'':12s}" + "".join(f"{c:>12s}" for c in CAMPS)
    print(header)
    for i in range(n_k):
        row = f"  {KITCHENS[i]:12s}" + "".join(f"{X[i,j]:>12.2f}" for j in range(n_c))
        print(row)
    total = sum(cost.flatten()[k]*x[k] for k in range(len(x)))
    print(f"\n  Total delivery cost : {total:,.2f} SAR")
    print(f"{'─'*58}")


# ─────────────────────────────────────────────────────────────
#  STEP 1 – Print input data
# ─────────────────────────────────────────────────────────────
print("\n" + "="*58)
print("  AI382 – Hajj Optimization | Variant B2 – Unbalanced Supply")
print("="*58)

print("\n  COST MATRIX (SAR / meal)")
header = f"  {'':12s}" + "".join(f"{c:>12s}" for c in CAMPS)
print(header)
for i, k in enumerate(KITCHENS):
    row = f"  {k:12s}" + "".join(f"{COST[i,j]:>12.0f}" for j in range(len(CAMPS)))
    print(row)

print(f"\n  Supply  : {dict(zip(KITCHENS, SUPPLY.tolist()))}")
print(f"  Demand  : {dict(zip(CAMPS, DEMAND.tolist()))}")
print(f"  Total supply : {SUPPLY.sum():.0f}  |  Total demand : {DEMAND.sum():.0f}  (unbalanced)")


# ─────────────────────────────────────────────────────────────
#  STEP 2 – LP Relaxation
# ─────────────────────────────────────────────────────────────
print("\n" + "="*58)
print("  LP RELAXATION (continuous variables)")
print("="*58)

lp_result = build_and_solve_lp(COST, SUPPLY, DEMAND, base_ub_rows=BASE_UB_ROWS)

if lp_result.status != 'optimal':
    print(f"  LP returned status: {lp_result.status}")
    sys.exit(1)

print(f"\n  LP Objective Value : {lp_result.obj:,.2f} SAR")

n_k, n_c = len(SUPPLY), len(DEMAND)
X_lp = lp_result.x.reshape(n_k, n_c)

print("\n  LP Solution (meals per route) :")
print(header)
for i in range(n_k):
    row = f"  {KITCHENS[i]:12s}"
    for j in range(n_c):
        v = X_lp[i, j]
        flag = " *" if abs(v - round(v)) > 1e-5 else "  "
        row += f"{v:>10.4f}{flag}"
    print(row)

if is_integer(lp_result.x):
    print("\n  → LP solution is already integer (no branching needed).")
    print("    NOTE: For Variant B2 the fractional character appears at")
    print("    specific cost/demand configurations. Verifying manually…")
else:
    print("\n  → LP solution contains FRACTIONAL values (marked with *)")
    print("    Branch and Bound is required.")


# ─────────────────────────────────────────────────────────────
#  STEP 3 – Branch and Bound
# ─────────────────────────────────────────────────────────────
print("\n" + "="*58)
print("  BRANCH AND BOUND")
print("="*58)

best_obj, best_x, tree_log = branch_and_bound(COST, SUPPLY, DEMAND, verbose=True, base_ub_rows=BASE_UB_ROWS)

print_solution(best_x, COST, SUPPLY, DEMAND, label="INTEGER OPTIMAL SOLUTION")

X_ip = best_x.reshape(n_k, n_c)

# Integrality gap
gap = best_obj - lp_result.obj
gap_pct = 100.0 * gap / abs(lp_result.obj) if lp_result.obj != 0 else 0
print(f"\n  LP Relaxation  : {lp_result.obj:,.2f} SAR")
print(f"  IP Optimum     : {best_obj:,.2f} SAR")
print(f"  Integrality Gap: {gap:.2f} SAR  ({gap_pct:.2f} %)")


# ─────────────────────────────────────────────────────────────
#  STEP 4 – Sensitivity: reduce Kitchen 1 supply by 20 %
# ─────────────────────────────────────────────────────────────
print("\n" + "="*58)
print("  SENSITIVITY ANALYSIS  (Supply[Kitchen 1] −20 %)")
print("="*58)

SUPPLY_S = SUPPLY.copy()
SUPPLY_S[0] = SUPPLY_S[0] * 0.80   # 180 → 144

new_total_supply = SUPPLY_S.sum()
new_total_demand = DEMAND.sum()
print(f"\n  New supply : {dict(zip(KITCHENS, SUPPLY_S.tolist()))}")
print(f"  Total supply = {new_total_supply:.0f}  |  Total demand = {new_total_demand:.0f}")

if new_total_supply < new_total_demand:
    print("\n  *** RESULT: Problem becomes INFEASIBLE ***")
    print("  Kitchen 1 can now only produce 144 meals/day.")
    print(f"  Combined capacity ({new_total_supply:.0f}) < total demand ({new_total_demand:.0f}).")
    print("  At least one camp cannot be fully served.")
    print("  → This shows how critical Kitchen 1's full capacity is.")
    result_s = build_and_solve_lp(COST, SUPPLY_S, DEMAND, base_ub_rows=BASE_UB_ROWS)
    print(f"\n  LP status with reduced supply: {result_s.status}")
    X_s = None
else:
    _, best_x_s, _ = branch_and_bound(COST, SUPPLY_S, DEMAND, verbose=False, base_ub_rows=BASE_UB_ROWS)
    print_solution(best_x_s, COST, SUPPLY_S, DEMAND, label="Sensitivity Solution (Supply K1 × 0.80)")
    X_s = best_x_s.reshape(n_k, n_c)
    changed = any(abs(X_ip[i,j] - X_s[i,j]) > 0.5
                  for i in range(n_k) for j in range(n_c))
    print(f"\n  Allocation changed: {'YES – different routing' if changed else 'NO – same routing'}")


# ─────────────────────────────────────────────────────────────
#  PLOTS
# ─────────────────────────────────────────────────────────────

# ── Plot 1: B&B Tree ──────────────────────────────────────────
def plot_bb_tree(tree_log, filename="results/bb_tree.png"):
    """Draw the Branch-and-Bound tree with labelled boxes for every node."""
    import matplotlib.patches as mpatches
    from collections import deque

    var_names = ["x₁₁", "x₁₂", "x₁₃", "x₂₁", "x₂₂", "x₂₃"]

    def pretty(desc):
        # turn "x[0]≤113" into "x₁₁ ≤ 113"
        for k, nm in enumerate(var_names):
            desc = desc.replace(f"x[{k}]", nm + " ")
        return desc.replace("≤", "≤ ").replace("≥", "≥ ").replace("  ", " ")

    children_map, root = {}, None
    for node in tree_log:
        if node.parent_id is None:
            root = node
        else:
            children_map.setdefault(node.parent_id, []).append(node)
    if root is None:
        return

    level_nodes, pos = {}, {}
    q = deque([(root, 0)])
    while q:
        n, lvl = q.popleft()
        level_nodes.setdefault(lvl, []).append(n)
        for ch in children_map.get(n.node_id, []):
            q.append((ch, lvl + 1))

    n_levels = len(level_nodes)
    max_width = max(len(v) for v in level_nodes.values())
    fig, ax = plt.subplots(figsize=(max(10, max_width * 4.5), max(5.5, n_levels * 2.8)))
    ax.set_xlim(0, 1); ax.set_ylim(-0.15, 1.12); ax.axis('off')

    for lvl, nodes in level_nodes.items():
        for k, node in enumerate(nodes):
            pos[node.node_id] = ((k + 1) / (len(nodes) + 1),
                                 0.95 - lvl * (0.95 / max(1, n_levels - 1)) * 0.85)

    # edges + branch labels
    for node in tree_log:
        if node.parent_id and node.parent_id in pos and node.node_id in pos:
            x0, y0 = pos[node.parent_id]; x1, y1 = pos[node.node_id]
            ax.annotate("", xy=(x1, y1 + 0.09), xytext=(x0, y0 - 0.09),
                        arrowprops=dict(arrowstyle="-", color="#555", lw=1.4), zorder=1)
            mx, my = (x0 + x1) / 2, (y0 + y1) / 2
            ax.text(mx, my, pretty(node.branch_desc), ha='center', va='center', fontsize=11,
                    fontweight='bold', color="#333",
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#999"), zorder=3)

    for node in tree_log:
        if node.node_id not in pos:
            continue
        x, y = pos[node.node_id]
        if node.pruned_why == 'infeasible':
            col, title, body = '#F44336', f"N{node.node_id}  INFEASIBLE", "Pruned immediately"
        elif node.pruned_why == 'bound':
            col, title, body = '#FF9800', f"N{node.node_id}  PRUNED", f"LP = {node.obj:,.2f} SAR"
        elif node.obj is not None and is_integer(node.x):
            col, title = '#2196F3', f"N{node.node_id}  INTEGER OPTIMAL ✓"
            body = f"Z = {node.obj:,.2f} SAR\n" + "  ".join(f"{int(round(v))}" for v in node.x)
        else:
            col, title = '#4CAF50', f"N{node.node_id}  " + ("ROOT (LP relaxation)" if node.parent_id is None else "FRACTIONAL")
            body = f"Z = {node.obj:,.2f} SAR" if node.obj is not None else ""
            if node.x is not None:
                fr = [f"{var_names[k]}={v:.2f}" for k, v in enumerate(node.x) if abs(v - round(v)) > 1e-6]
                if fr:
                    body += "\nfractional: " + ", ".join(fr[:2]) + (" …" if len(fr) > 2 else "")
        ax.text(x, y, f"{title}\n{body}", ha='center', va='center', fontsize=10.5,
                color='white', fontweight='bold', linespacing=1.5,
                bbox=dict(boxstyle="round,pad=0.7", fc=col, ec="none"), zorder=4)

    patches = [
        mpatches.Patch(color='#4CAF50', label='Fractional LP (branch)'),
        mpatches.Patch(color='#2196F3', label='Integer feasible'),
        mpatches.Patch(color='#FF9800', label='Pruned by bound'),
        mpatches.Patch(color='#F44336', label='Infeasible (pruned)'),
    ]
    ax.legend(handles=patches, loc='upper center', bbox_to_anchor=(0.5, -0.02),
              ncol=4, fontsize=10, frameon=False)
    ax.set_title("Branch-and-Bound Tree – Variant B2", fontsize=15, fontweight='bold', pad=12)
    ax.text(0.5, -0.13, "Integer solution order: x₁₁ x₁₂ x₁₃ x₂₁ x₂₂ x₂₃", ha='center',
            fontsize=9, color='#666')
    fig.tight_layout()
    fig.savefig(filename, dpi=170, bbox_inches='tight')
    plt.close(fig)
    print(f"\n  [Plot saved] {filename}")


# ── Plot 2: Allocation bar chart ──────────────────────────────
def plot_allocation(X_ip, filename="results/solution_flow.png"):
    fig, ax = plt.subplots(figsize=(9, 5))
    x_pos   = np.arange(len(CAMPS))
    width   = 0.32
    colors  = ['#1565C0', '#E65100']

    for i, (kitchen, col) in enumerate(zip(KITCHENS, colors)):
        ax.bar(x_pos + (i - 0.5) * width, X_ip[i], width,
               label=kitchen, color=col, alpha=0.85, edgecolor='black', linewidth=0.6)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(CAMPS, fontsize=11)
    ax.set_ylabel("Meals delivered", fontsize=11)
    ax.set_title("Optimal Meal Allocation per Route  –  Variant B2", fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)

    # Annotate bars
    for i in range(len(KITCHENS)):
        for j in range(len(CAMPS)):
            v = X_ip[i, j]
            if v > 0:
                ax.text(j + (i - 0.5) * width, v + 1, f"{v:.0f}",
                        ha='center', va='bottom', fontsize=9)

    # Demand line
    ax.hlines(DEMAND, x_pos - 0.4, x_pos + 0.4,
              colors='red', linestyles='--', linewidth=1.4, label='Demand')
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  [Plot saved] {filename}")


# ── Plot 3: Cost heat-map ─────────────────────────────────────
def plot_cost_heatmap(cost, filename="results/cost_heatmap.png"):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    im = ax.imshow(cost, cmap='YlOrRd', aspect='auto')
    ax.set_xticks(range(len(CAMPS)))
    ax.set_xticklabels(CAMPS, fontsize=10)
    ax.set_yticks(range(len(KITCHENS)))
    ax.set_yticklabels(KITCHENS, fontsize=10)
    ax.set_title("Delivery Cost Matrix (SAR/meal)  –  Variant B2",
                 fontsize=11, fontweight='bold')
    plt.colorbar(im, ax=ax, label='SAR per meal')
    for i in range(len(KITCHENS)):
        for j in range(len(CAMPS)):
            ax.text(j, i, f"{cost[i,j]:.0f}",
                    ha='center', va='center', fontsize=12, fontweight='bold',
                    color='black')
    fig.tight_layout()
    fig.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  [Plot saved] {filename}")


print("\n" + "="*58)
print("  GENERATING PLOTS")
print("="*58)
plot_bb_tree(tree_log)
plot_allocation(X_ip)
plot_cost_heatmap(COST)

print("\n  All done.  Check the 'results/' folder for figures.\n")
