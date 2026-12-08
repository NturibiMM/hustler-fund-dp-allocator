"""
src/environment.py

Stochastic environment for the Hustler Fund Dual-Mandate Capital Allocator:
  - Loads YAML configuration and builds the discretized capital state grid
  - Generates the feasible allocation simplex respecting policy constraints
  - Draws regime-dependent Beta default shocks and computes program gross returns
  - Evaluates dual-mandate inclusion utility, solvency penalties, and terminal value
"""

from typing import Dict, Any, Tuple, List
import numpy as np
import yaml


PROGRAM_NAMES: List[str] = ["Personal", "Group", "Bridge", "TBill_Reserve"]


def load_config(config_path: str = "config/fund_params.yaml") -> Dict[str, Any]:
	with open(config_path, "r", encoding="utf-8") as f:
		return yaml.safe_load(f)


def beta_params_from_mean_std(mean: float, std: float) -> Tuple[float, float]:
	"""Convert target (mean, std) on (0, 1) to Beta(alpha, beta) shape parameters."""
	if mean <= 0.0 or std <= 0.0:
		return 0.0, 0.0
	var = std ** 2
	max_var = mean * (1.0 - mean)
	if var >= max_var:
		raise ValueError(f"Std {std} is too large for mean {mean} on (0, 1).")
	common = (mean * (1.0 - mean) / var) - 1.0
	return mean * common, (1.0 - mean) * common


class HustlerFundEnv:
	"""Encapsulates state space, action space, stochastic transitions, and dual-mandate rewards."""

	def __init__(self, config_path: str = "config/fund_params.yaml"):
		self.cfg = load_config(config_path)
		self.rng = np.random.default_rng(self.cfg["project"]["random_seed"])

		# Horizon & discounting
		self.T: int = self.cfg["project"]["horizon_quarters"]
		self.gamma: float = self.cfg["project"]["discount_factor"]

		# Capital grid
		grid_cfg = self.cfg["capital_grid"]
		self.w_init: float = grid_cfg["initial_capital"]
		self.w_min: float = grid_cfg["min_capital"]
		self.w_max: float = grid_cfg["max_capital"]
		self.w_floor: float = grid_cfg["solvency_floor"]
		self.w_grid: np.ndarray = np.linspace(self.w_min, self.w_max, grid_cfg["n_grid_points"])

		# Dual-mandate parameters
		obj_cfg = self.cfg["dual_mandate_objective"]
		self.eta: float = obj_cfg["inclusion_concavity_eta"]
		self.lam: float = obj_cfg["solvency_penalty_lambda"]
		self.term_weight: float = obj_cfg["terminal_wealth_weight"]

		# Macro Markov chain
		self.regime_names: List[str] = self.cfg["macro_regimes"]["names"]
		self.P_macro: np.ndarray = np.array(self.cfg["macro_regimes"]["transition_matrix"], dtype=float)
		self.n_regimes: int = len(self.regime_names)

		# Program vectors aligned to PROGRAM_NAMES
		prog_cfg = self.cfg["programs"]
		self.yields = np.array([prog_cfg[p]["quarterly_yield"] for p in PROGRAM_NAMES], dtype=float)
		self.costs = np.array([prog_cfg[p]["admin_cost"] for p in PROGRAM_NAMES], dtype=float)
		self.recoveries = np.array([prog_cfg[p]["recovery_rate"] for p in PROGRAM_NAMES], dtype=float)
		self.reach_per_b = np.array([prog_cfg[p]["reach_per_billion"] for p in PROGRAM_NAMES], dtype=float)

		# Feasible allocation action matrix: shape (n_actions, 4)
		self.actions: np.ndarray = self._build_action_grid()
		self.n_actions: int = len(self.actions)

		# Precompute Monte Carlo quadrature gross-return matrices per regime:
		# shape: (n_regimes, n_draws, 4)
		n_draws = self.cfg["solver"]["n_quadrature_draws"]
		self.quadrature_returns: np.ndarray = self._sample_program_returns(n_draws)

	def _build_action_grid(self) -> np.ndarray:
		"""Enumerate all allocation vectors on the 4-program simplex meeting policy constraints."""
		act_cfg = self.cfg["action_space"]
		step = act_cfg["grid_step"]
		n_steps = int(round(1.0 / step))
		min_pg = act_cfg["min_personal_plus_group"] - 1e-9
		max_tb = act_cfg["max_tbill_reserve"] + 1e-9

		feasible = []
		for i in range(n_steps + 1):
			for j in range(n_steps + 1 - i):
				for k in range(n_steps + 1 - i - j):
					m = n_steps - i - j - k
					w = np.array([i, j, k, m], dtype=float) * step
					if (w[0] + w[1]) >= min_pg and w[3] <= max_tb:
						feasible.append(w)

		if not feasible:
			raise ValueError("No feasible allocations satisfy the policy constraints in fund_params.yaml.")
		return np.array(feasible, dtype=float)

	def _sample_program_returns(
		self, n_draws: int, rng: np.random.Generator | None = None
	) -> np.ndarray:
		"""
		Sample gross period return multipliers for all 4 programs across each macro regime.
		Gross return for program i: (1 - D_i)*(1 + r_i) + D_i*rho_i - c_i
		Returns array of shape (n_regimes, n_draws, 4).
		"""
		gen = self.rng if rng is None else rng
		prog_cfg = self.cfg["programs"]
		returns = np.zeros((self.n_regimes, n_draws, len(PROGRAM_NAMES)), dtype=float)

		for r_idx, r_name in enumerate(self.regime_names):
			for p_idx, p_name in enumerate(PROGRAM_NAMES):
				d_cfg = prog_cfg[p_name]["default_rate"][r_name]
				if d_cfg["mean"] > 0.0 and d_cfg["std"] > 0.0:
					a, b = beta_params_from_mean_std(d_cfg["mean"], d_cfg["std"])
					defaults = gen.beta(a, b, size=n_draws)
				else:
					defaults = np.zeros(n_draws, dtype=float)

				gross_ret = (
					(1.0 - defaults) * (1.0 + self.yields[p_idx])
					+ defaults * self.recoveries[p_idx]
					- self.costs[p_idx]
				)
				returns[r_idx, :, p_idx] = gross_ret

		return returns

	def inclusion_utility(self, capital: np.ndarray, action_weights: np.ndarray) -> np.ndarray:
		"""
		Compute concave inclusion utility from allocating `capital` across `action_weights`.
		Supports vectorized capital (shape N, 1) and action_weights (shape 1, A, 4) or 1D inputs.
		"""
		# Effective borrowers reached (in 100,000s) per unit of capital
		reach_rate = np.dot(action_weights, self.reach_per_b)
		borrowers_reached = np.maximum(capital * reach_rate, 0.0)
		return np.power(borrowers_reached, self.eta)

	def solvency_penalty(self, next_capital: np.ndarray) -> np.ndarray:
		"""Linear-quadratic penalty when post-shock capital falls below the solvency floor."""
		shortfall = np.maximum(self.w_floor - next_capital, 0.0)
		return self.lam * (shortfall + 0.25 * np.square(shortfall))

	def terminal_value(self, terminal_capital: np.ndarray) -> np.ndarray:
		"""
		Terminal value V_T(W) rewarding preserved revolving capital at horizon T,
		while sharply penalizing any terminal shortfall below the solvency floor.
		"""
		return self.term_weight * terminal_capital - self.solvency_penalty(terminal_capital)


if __name__ == "__main__":
	env = HustlerFundEnv()
	print(f"Loaded HustlerFundEnv successfully:")
	print(f"  Capital grid      : {len(env.w_grid)} states ({env.w_min:.1f} to {env.w_max:.1f} KES B)")
	print(f"  Feasible actions  : {env.n_actions} allocation combinations")
	for r_idx, r_name in enumerate(env.regime_names):
		mean_rets = (env.quadrature_returns[r_idx].mean(axis=0) - 1.0) * 100
		ret_str = ", ".join(f"{p}: {m:+.2f}%" for p, m in zip(PROGRAM_NAMES, mean_rets))
		print(f"  Expected Qtr Ret ({r_name:6s}): {ret_str}")
