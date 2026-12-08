# Hustler Fund Dual-Mandate Capital Allocator (Stochastic Dynamic Programming)

A finite-horizon **Stochastic Dynamic Programming (SDP)** engine for optimizing capital allocation across Kenya's Hustler Fund lending windows (**Personal**, **Group/Chama**, **Bridge**, and a **T-Bill Liquidity Reserve**).

With fresh National Treasury allocations to the Financial Inclusion Fund set to zero from FY 2026/27, the fund must operate strictly as a self-sustaining revolving pool. This project formulates the trade-off between **broad financial inclusion** and **revolving-capital solvency** as a multi-period Markov Decision Process (MDP) solved via backward induction.

---

## Problem Formulation

At each quarterly rebalancing period $t = 0, \dots, T-1$, the fund observes its available revolving capital $W_t$ and the macroeconomic credit regime $M_t \in \{\text{Normal}, \text{Stress}\}$, then chooses an allocation vector $a_t = (w_{\text{pers}}, w_{\text{group}}, w_{\text{bridge}}, w_{\text{res}})$ on the feasible policy simplex:

$$V_t(W_t, M_t) = \max_{a_t \in \mathcal{A}} \left\{ U_{\text{inclusion}}(W_t, a_t) + \mathbb{E}\Big[ -\text{Penalty}(W_{t+1} < W_{\text{floor}}) + \gamma \, V_{t+1}(W_{t+1}, M_{t+1}) \,\Big\vert{}\, W_t, M_t, a_t \Big] \right\}$$

* **Inclusion Utility:** Concave utility $U(N) = N^\eta$ ($\eta = 0.65$) capturing diminishing marginal social utility of borrowers reached per shilling deployed.
* **Stochastic Transitions:** Regime-dependent Beta-distributed default shocks across lending windows, coupled with a 2-state Markov chain for macroeconomic transitions.
* **Policy Constraints:** Enforces a minimum inclusion floor (`Personal + Group >= 20%`) and a liquidity buffer cap (`TBill_Reserve <= 50%`) so the optimizer cannot abandon the fund's social mandate.

---

## Repository Structure

```text
hustler-fund-dp-allocator/
├── config/
│   └── fund_params.yaml           # Program PDs, yields, macro Markov matrix & policy bounds
├── src/
│   ├── __init__.py
│   ├── environment.py             # State/action grids, Beta default shocks & reward functions
│   ├── dp_solver.py               # Backward-induction Bellman solver & Myopic baseline
│   └── simulator.py               # 1,000-path Common Random Numbers Monte Carlo backtester
├── notebooks/
│   └── policy_walkthrough.ipynb   # Optimal policy maps, capital survival curves & frontier
├── tests/
│   └── test_dp_allocator.py       # Pytest checks (Bellman monotonicity, constraints, dominance)
├── requirements.txt
└── README.md