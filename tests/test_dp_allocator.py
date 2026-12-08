"""
tests/test_dp_allocator.py

Pytest unit tests verifying mathematical, stochastic, and policy-constraint
invariants of the Hustler Fund Dual-Mandate Dynamic Programming Allocator.
"""

import numpy as np
import pytest

from src.environment import HustlerFundEnv, beta_params_from_mean_std
from src.dp_solver import DynamicProgramSolver
from src.simulator import (
	STATIC_HEURISTIC_WEIGHTS,
	generate_simulation_scenarios,
	simulate_policy,
)


@pytest.fixture(scope="module")
def solved_system():
	env = HustlerFundEnv("config/fund_params.yaml")
	solver = DynamicProgramSolver(env)
	solver.solve()
	return env, solver


def test_macro_transition_matrix_is_stochastic(solved_system):
	env, _ = solved_system
	row_sums = env.P_macro.sum(axis=1)
	assert np.allclose(row_sums, 1.0, atol=1e-9)
	assert np.all(env.P_macro >= 0.0) and np.all(env.P_macro <= 1.0)


def test_beta_parameter_moment_matching():
	mean, std = 0.09, 0.025
	a, b = beta_params_from_mean_std(mean, std)
	implied_mean = a / (a + b)
	implied_std = np.sqrt((a * b) / (((a + b) ** 2) * (a + b + 1.0)))
	assert np.isclose(implied_mean, mean, atol=1e-9)
	assert np.isclose(implied_std, std, atol=1e-9)


def test_action_grid_respects_policy_constraints(solved_system):
	env, _ = solved_system
	min_pg = env.cfg["action_space"]["min_personal_plus_group"]
	max_tb = env.cfg["action_space"]["max_tbill_reserve"]

	# Every feasible action must sum to 1 and satisfy inclusion floor & T-Bill cap.
	assert np.allclose(env.actions.sum(axis=1), 1.0, atol=1e-9)
	assert np.all(env.actions >= -1e-9)
	assert np.all((env.actions[:, 0] + env.actions[:, 1]) >= min_pg - 1e-9)
	assert np.all(env.actions[:, 3] <= max_tb + 1e-9)


def test_value_function_monotonicity_in_capital_and_regime(solved_system):
	env, solver = solved_system

	# Higher capital must never decrease value.
	for t in range(env.T + 1):
		for r in range(env.n_regimes):
			diffs = np.diff(solver.V[t, :, r])
			assert np.all(diffs >= -1e-6), (
				f"Non-monotone value function at t={t}, regime={r}"
			)

	# Normal regime (0) dominates Stress regime (1) at positive capital states.
	for t in range(env.T):
		assert np.all(solver.V[t, 1:, 0] >= solver.V[t, 1:, 1] - 1e-6)


def test_dp_outperforms_static_heuristic_on_dual_mandate_objective(solved_system):
	env, solver = solved_system
	regimes, returns = generate_simulation_scenarios(env, n_paths=300, seed=99)

	dp_sim = simulate_policy(
		env, lambda t, w, r: solver.get_dp_action(t, w, r), regimes, returns
	)
	static_sim = simulate_policy(
		env, lambda t, w, r: STATIC_HEURISTIC_WEIGHTS, regimes, returns
	)

	assert dp_sim["total_objective"].mean() > static_sim["total_objective"].mean()
