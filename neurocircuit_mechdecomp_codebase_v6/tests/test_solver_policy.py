"""Solver propagation / failure policy; deliberately does not require PyTorch."""
import unittest
from neurocircuit.utils.solver_policy import (
    solve_cg, checkpoint_preconditioner, validate_preconditioner,
)


def info(residual=1e-6, converged=True):
    return dict(iterations=4, relative_residual=residual, converged=converged)


class SolverPolicyTests(unittest.TestCase):
    def test_block_forwards_and_checks_all_draws(self):
        result = {"history": [info()], "posterior_history": [info(), info()]}
        seen = []
        def solver(*args, **kwargs):
            seen.append(kwargs)
            return result
        self.assertIs(solve_cg(solver, preconditioner="temporal_block",
                               posterior_draws=2, n_steps=40), result)
        self.assertEqual(seen, [dict(preconditioner="temporal_block",
                                     posterior_draws=2, n_steps=40)])

    def test_any_bad_map_or_draw_stops_fit(self):
        for result in (
            {"history": [info(0.1, False)], "posterior_history": [info()]},
            {"history": [info()], "posterior_history": [info(0.1, False)]},
            {"history": [info()], "posterior_history": [info(float("nan"))]},
            {"history": [info()], "posterior_history": [info(0.1)]},
            {"history": [info()], "posterior_history": []},
            {"history": [], "posterior_history": [info()]},
        ):
            with self.subTest(result=result), self.assertRaises(RuntimeError):
                solve_cg(lambda **kw: result, preconditioner="temporal_block",
                         posterior_draws=1, context="smoke")

    def test_legacy_diagonal_retains_diagnostics(self):
        result = {"history": [info(0.1, False)]}
        self.assertIs(solve_cg(lambda **kw: result), result)

    def test_checkpoint_preserves_selection_and_legacy_default(self):
        config = dict(architecture="persistent", mode="neural", estimator="joint_calibrated")
        self.assertEqual(checkpoint_preconditioner(config), "diagonal")
        self.assertEqual(checkpoint_preconditioner(dict(config, preconditioner="temporal_block")),
                         "temporal_block")

    def test_block_rejects_nonstatic_or_non_cg_modes(self):
        for arch, mode, estimator in (
            ("gated", "neural", "joint_calibrated"),
            ("persistent", "bold", "joint_cg"),
            ("persistent", "neural", "ridge"),
        ):
            with self.subTest(arch=arch, mode=mode, estimator=estimator), self.assertRaises(ValueError):
                validate_preconditioner("temporal_block", arch=arch, mode=mode, estimator=estimator)


if __name__ == "__main__":
    unittest.main()
