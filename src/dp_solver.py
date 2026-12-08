"""
src/dp_solver.py

Finite-horizon Stochastic Dynamic Programming (SDP) solver for the
Hustler Fund Dual-Mandate Capital Allocator:
  - Solves the Bellman equation via backward induction from t = T-1 down to 0
  - Uses linear interpolation across the discretized capital grid for V_{t+1}(W_{t+1}, M_{t+1})
  - Computes a Myopic single-period benchmark policy (ignoring continuation value)
"""

from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd

from src.environment import HustlerFundEnv, PROGRAM_NAMES


class DynamicProgramSolver:
	"""Solves for the optimal state-dependent allocation policy pi*(t, W_t, M_t)."""

	def __init__(self, env: HustlerFundEnv):
		self.env = env
		self.n_grid = len(env.w_grid)
		self.V: np.ndarray = np.zeros((env.T + 1, self.n_grid, env.n_regimes), dtype=float)
		self.policy_idx: np.ndarray = np.zeros((env.T, self.n_grid, env.n_regimes), dtype=int)
		self.myopic_idx: np.ndarray = np.zeros((self.n_grid, env.n_regimes), dtype=int)
		self.is_solved: bool = False

	def solve(self) -> Tuple[np.ndarray, np.ndarray]:
		"""Run backward induction over the finite horizon T."""
		env = self.env

		# 1. Terminal boundary condition V_T(W, M)
		terminal_vals = env.terminal_value(env.w_grid)
		for r in range(env.n_regimes):
			self.V[env.T, :, r] = terminal_vals

		# Precompute portfolio gross return multipliers per regime:
		# shape: (n_regimes, n_actions, n_draws)
		port_returns = np.einsum("ap,rdp->rad", env.actions, env.quadrature_returns)

		# 2. Precompute Myopic single-period policy (ignores continuation value V_{t+1})
		for r in range(env.n_regimes):
			ret_r = port_returns[r]  # (n_actions, n_draws)
			for w_idx, w in enumerate(env.w_grid):
				inc_util = env.inclusion_utility(w, env.actions)
				next_w = np.clip(w * ret_r, env.w_min, env.w_max)
				exp_penalty = np.mean(env.solvency_penalty(next_w), axis=1)
				self.myopic_idx[w_idx, r] = int(np.argmax(inc_util - exp_penalty))

		# 3. Backward induction: t = T-1 down to 0
		for t in range(env.T - 1, -1, -1):
			v_next = self.V[t + 1]  # shape: (n_grid, n_regimes)

			for r in range(env.n_regimes):
				ret_r = port_returns[r]  # (n_actions, n_draws)
				trans_probs = env.P_macro[r]

				for w_idx, w in enumerate(env.w_grid):
					inc_util = env.inclusion_utility(w, env.actions)  # (n_actions,)
					next_w = np.clip(w * ret_r, env.w_min, env.w_max)  # (n_actions, n_draws)

					# Expected continuation value across next-period macro regimes
					exp_v_next = np.zeros_like(next_w)
					for r_next in range(env.n_regimes):
						if trans_probs[r_next] > 0.0:
							exp_v_next += trans_probs[r_next] * np.interp(
								next_w, env.w_grid, v_next[:, r_next]
							)

					penalties = env.solvency_penalty(next_w)
					q_values = inc_util + np.mean(-penalties + env.gamma * exp_v_next, axis=1)

					best_a = int(np.argmax(q_values))
					self.V[t, w_idx, r] = q_values[best_a]
					self.policy_idx[t, w_idx, r] = best_a

		self.is_solved = True
		return self.V, self.policy_idx

	def _nearest_grid_idx(self, capital: float) -> int:
		return int(np.argmin(np.abs(self.env.w_grid - capital)))

	def get_dp_action(self, t: int, capital: float, regime: int) -> np.ndarray:
		"""Return optimal DP allocation vector for state (t, capital, regime)."""
		if not self.is_solved:
			raise RuntimeError("Call solve() before querying the optimal policy.")
		w_idx = self._nearest_grid_idx(capital)
		return self.env.actions[self.policy_idx[t, w_idx, regime]]

	def get_myopic_action(self, capital: float, regime: int) -> np.ndarray:
		"""Return myopic single-period allocation vector for state (capital, regime)."""
		if not self.is_solved:
			raise RuntimeError("Call solve() before querying the myopic policy.")
		w_idx = self._nearest_grid_idx(capital)
		return self.env.actions[self.myopic_idx[w_idx, regime]]

	def export_policy_table(self, t: int = 0) -> pd.DataFrame:
		"""Export the optimal allocation policy across capital levels and regimes at quarter t."""
		if not self.is_solved:
			raise RuntimeError("Call solve() before exporting the policy table.")

		rows = []
		for r_idx, r_name in enumerate(self.env.regime_names):
			for w_idx, w in enumerate(self.env.w_grid):
				weights = self.env.actions[self.policy_idx[t, w_idx, r_idx]]
				row: Dict[str, Any] = {
					"quarter": t,
					"regime": r_name,
					"capital_kes_b": round(float(w), 3),
					"value_fn": round(float(self.V[t, w_idx, r_idx]), 4),
				}
				for p_name, p_w in zip(PROGRAM_NAMES, weights):
					row[f"w_{p_name.lower()}"] = round(float(p_w), 2)
				rows.append(row)
		return pd.DataFrame(rows)


if __name__ == "__main__":
	env = HustlerFundEnv()
	solver = DynamicProgramSolver(env)
	solver.solve()

	policy_t0 = solver.export_policy_table(t=0)
	sample_levels = [4.0, 6.0, 8.0, 10.0, 12.0, 14.0]
	view = policy_t0[policy_t0["capital_kes_b"].isin(sample_levels)]

	print("=== Optimal DP Allocation Policy at Quarter 0 ===")
	print(view.to_string(index=False))
