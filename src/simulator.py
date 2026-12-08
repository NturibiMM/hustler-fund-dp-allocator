"""
src/simulator.py

Monte Carlo backtesting engine comparing three Hustler Fund allocation strategies
under identical macroeconomic and default-shock paths (Common Random Numbers):
  1. Optimal Dynamic Programming Policy pi*(t, W_t, M_t)
  2. Myopic Single-Period Optimizer (ignores future capital depletion)
  3. Static Heuristic Policy (fixed 60% Personal / 25% Group / 15% Bridge / 0% Reserve)
"""

from pathlib import Path
from typing import Dict, Any, Callable, Tuple

import numpy as np
import pandas as pd

from src.environment import HustlerFundEnv, PROGRAM_NAMES
from src.dp_solver import DynamicProgramSolver


STATIC_HEURISTIC_WEIGHTS = np.array([0.60, 0.25, 0.15, 0.00], dtype=float)


def generate_simulation_scenarios(
	env: HustlerFundEnv,
	n_paths: int = 1000,
	seed: int = 2026,
	initial_regime: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
	"""Generate shared macro regimes and program returns for common random numbers.

	Returns arrays with shapes ``(n_paths, T)`` and ``(n_paths, T, 4)``.
	"""
	if n_paths <= 0:
		raise ValueError("n_paths must be positive")
	if not 0 <= initial_regime < env.n_regimes:
		raise ValueError("initial_regime must identify a valid macro regime")

	rng = np.random.default_rng(seed)
	T = env.T

	# Simulate macroeconomic regime paths using the configured transition matrix.
	regimes = np.zeros((n_paths, T), dtype=int)
	regimes[:, 0] = initial_regime
	for t in range(1, T):
		previous_regimes = regimes[:, t - 1]
		stress_probability = env.P_macro[previous_regimes, 1]
		regimes[:, t] = (rng.random(n_paths) < stress_probability).astype(int)

	# Draw regime-conditional returns once, then select matching draws per path.
	sampled_by_regime = env._sample_program_returns(n_draws=n_paths * T, rng=rng)
	sampled_by_regime = sampled_by_regime.reshape(
		env.n_regimes, n_paths, T, len(PROGRAM_NAMES)
	)

	returns = np.zeros((n_paths, T, len(PROGRAM_NAMES)), dtype=float)
	for regime in range(env.n_regimes):
		mask = regimes == regime
		returns[mask] = sampled_by_regime[regime][mask]

	return regimes, returns


def simulate_policy(
	env: HustlerFundEnv,
	policy_fn: Callable[[int, float, int], np.ndarray],
	regimes: np.ndarray,
	returns: np.ndarray,
) -> Dict[str, np.ndarray]:
	"""Roll a policy forward across all Monte Carlo paths."""
	regimes = np.asarray(regimes)
	returns = np.asarray(returns)
	if regimes.ndim != 2:
		raise ValueError("regimes must have shape (n_paths, T)")
	n_paths, T = regimes.shape
	expected_returns_shape = (n_paths, T, len(PROGRAM_NAMES))
	if returns.shape != expected_returns_shape:
		raise ValueError(f"returns must have shape {expected_returns_shape}")
	if T != env.T:
		raise ValueError(f"scenario horizon must match env.T ({env.T})")

	capital = np.zeros((n_paths, T + 1), dtype=float)
	capital[:, 0] = env.w_init
	borrowers_100k = np.zeros((n_paths, T), dtype=float)
	allocations = np.zeros((n_paths, T, len(PROGRAM_NAMES)), dtype=float)
	total_objective = np.zeros(n_paths, dtype=float)

	for t in range(T):
		discount = env.gamma ** t
		for path in range(n_paths):
			current_capital = capital[path, t]
			current_regime = int(regimes[path, t])
			action = np.asarray(policy_fn(t, current_capital, current_regime), dtype=float)
			if action.shape != (len(PROGRAM_NAMES),):
				raise ValueError("policy action must have one weight per program")
			allocations[path, t] = action

			reach = current_capital * float(np.dot(action, env.reach_per_b))
			borrowers_100k[path, t] = reach
			inclusion_utility = float(env.inclusion_utility(current_capital, action))

			portfolio_return = float(np.dot(action, returns[path, t]))
			next_capital = float(
				np.clip(current_capital * portfolio_return, env.w_min, env.w_max)
			)
			capital[path, t + 1] = next_capital

			penalty = float(env.solvency_penalty(next_capital))
			total_objective[path] += discount * (inclusion_utility - penalty)

	total_objective += (env.gamma ** T) * env.terminal_value(capital[:, T])

	return {
		"capital": capital,
		"borrowers_100k": borrowers_100k,
		"allocations": allocations,
		"total_objective": total_objective,
	}


def run_benchmark(
	config_path: str = "config/fund_params.yaml",
	n_paths: int = 1000,
	out_dir: str = "data/processed",
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, np.ndarray]]]:
	"""Solve DP, backtest all three strategies, and save comparison metrics."""
	env = HustlerFundEnv(config_path)
	solver = DynamicProgramSolver(env)
	solver.solve()

	regimes, returns = generate_simulation_scenarios(env, n_paths=n_paths)
	strategies = {
		"Optimal_DP": lambda t, w, r: solver.get_dp_action(t, w, r),
		"Myopic_Single_Period": lambda t, w, r: solver.get_myopic_action(w, r),
		"Static_Heuristic": lambda t, w, r: STATIC_HEURISTIC_WEIGHTS,
	}

	results: Dict[str, Dict[str, np.ndarray]] = {}
	summary_rows = []
	for name, policy in strategies.items():
		simulation = simulate_policy(env, policy, regimes, returns)
		results[name] = simulation

		terminal_capital = simulation["capital"][:, -1]
		minimum_capital = simulation["capital"][:, 1:].min(axis=1)
		cumulative_borrowers_millions = (
			simulation["borrowers_100k"].sum(axis=1) / 10.0
		)
		average_allocation = simulation["allocations"].mean(axis=(0, 1))

		summary_rows.append(
			{
				"strategy": name,
				"mean_terminal_kes_b": round(float(terminal_capital.mean()), 2),
				"p05_terminal_kes_b": round(float(np.percentile(terminal_capital, 5)), 2),
				"prob_breach_floor_pct": round(
					float(100.0 * np.mean(minimum_capital < env.w_floor)), 1
				),
				"cum_borrowers_millions": round(
					float(cumulative_borrowers_millions.mean()), 2
				),
				"mean_objective": round(
					float(simulation["total_objective"].mean()), 2
				),
				"avg_w_personal": round(float(average_allocation[0]), 2),
				"avg_w_group": round(float(average_allocation[1]), 2),
				"avg_w_bridge": round(float(average_allocation[2]), 2),
				"avg_w_tbill": round(float(average_allocation[3]), 2),
			}
		)

	summary_df = pd.DataFrame(summary_rows)
	output_path = Path(out_dir)
	output_path.mkdir(parents=True, exist_ok=True)
	summary_df.to_csv(output_path / "benchmark_summary.csv", index=False)
	solver.export_policy_table(t=0).to_csv(
		output_path / "optimal_policy_t0.csv", index=False
	)

	print(f"\n=== 4-Year Monte Carlo Policy Benchmark ({n_paths:,} Paths) ===")
	print(summary_df.to_string(index=False))
	print(f"\nSaved outputs to '{output_path}'")

	return summary_df, results


if __name__ == "__main__":
	run_benchmark()
