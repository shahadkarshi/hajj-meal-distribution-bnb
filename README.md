# Hajj Meal Distribution — Integer Programming with Branch & Bound (from scratch)

Course project for **AI382 – Introduction to Artificial Intelligence** (Domain B, Variant B2 – Unbalanced Supply).

We model daily meal delivery from **2 central kitchens** to **3 pilgrim camps** during Hajj as an Integer Program, and solve it with a **two-phase Simplex LP solver and a Branch & Bound engine written from scratch in Python**. No scipy, PuLP or other solver library is used (NumPy only for arrays, Matplotlib for plots).

> The data is a synthetic course scenario, not real Hajj logistics data.

## Problem

Minimise total delivery cost (SAR/day), with integer meals:

| Cost (SAR/meal) | Camp 1 | Camp 2 | Camp 3 | Supply |
|---|---|---|---|---|
| Kitchen 1 | 8 | 14 | 22 | ≤ 180 |
| Kitchen 2 | 16 | 11 | 13 | ≤ 170 |
| **Demand** | 150 | 90 | 110 | |

Two joint operational constraints:

- **OC-1 (shared lorry fleet):** x₁₁ + x₂₃ ≤ 190
- **OC-2 (shared cold storage):** x₁₃ + x₂₂ ≤ 90

These constraints break the total unimodularity of the transportation matrix, so the LP relaxation is fractional and Branch & Bound is needed.

## Results

| | Value |
|---|---|
| LP relaxation (lower bound) | 4,313.33 SAR |
| **Integer optimum** | **4,315.00 SAR/day** |
| Integrality gap | 1.67 SAR (0.04%) |
| B&B nodes explored | 3 |

Optimal plan: Kitchen 1 → (113, 34, 33), Kitchen 2 → (37, 56, 77). Both kitchens run at full capacity, and OC-1 is binding (190/190).

**Sensitivity:** cutting Kitchen 1 capacity by 20% (180 → 144) makes the problem infeasible (314 supply vs 350 demand). The system has zero slack.

![Branch and Bound tree](results/bb_tree.png)
![Optimal allocation](results/solution_flow.png)

## Run

```bash
pip install numpy matplotlib
python main.py
```

Plots are written to `results/`.

## Files

- `optimizer.py`: two-phase Simplex (`SimplexLP`) and `branch_and_bound`
- `main.py`: solves the problem, runs the sensitivity analysis, draws the plots
- `data/variant_b2_data.csv`: costs, supply, demand and operational constraints
- `results/`: B&B tree, allocation chart, cost heatmap

## Team

Ghala Alhejaili · Linah Alhejaili · Sadeem Aljayyar · Shahad Karshi
Instructor: Ms. Reem Aljuhani
