"""Explicit CG solver selection and fail-closed policy for validated static fits."""
from __future__ import annotations

from math import isfinite

CG_PRECONDITIONERS = ("diagonal", "temporal_block")
CG_ESTIMATORS = ("joint_cg", "joint_calibrated", "joint_calibrated_em", "joint_spectral")


def validate_preconditioner(preconditioner, *, arch, mode, estimator):
    if preconditioner not in CG_PRECONDITIONERS:
        raise ValueError(f"Unknown CG preconditioner: {preconditioner}")
    if preconditioner == "temporal_block" and (
        arch != "persistent" or mode != "neural" or estimator not in CG_ESTIMATORS
    ):
        raise ValueError("Temporal block requires static persistent neural joint CG inference")
    return preconditioner


def solve_cg(solver, *args, preconditioner="diagonal", context="", **kwargs):
    """Keep legacy behavior for diagonal; never consume unconverged block solves.

    The callable is the same underlying full-objective CG estimator. No solver
    fallback or tolerance relaxation is performed during training/evaluation.
    """
    if preconditioner not in CG_PRECONDITIONERS:
        raise ValueError(f"Unknown CG preconditioner: {preconditioner}")
    result = solver(*args, preconditioner=preconditioner, **kwargs)
    if preconditioner == "temporal_block":
        maps = result["history"]
        draws = result.get("posterior_history", [])
        if not maps or len(draws) != kwargs.get("posterior_draws", 0):
            raise RuntimeError(f"Missing CG convergence diagnostics ({context})")
        tol = kwargs.get("tol", 1e-5)
        for phase, entries in (("MAP", maps), ("posterior draw", draws)):
            for info in entries:
                residual = float(info["relative_residual"])
                if not (info["converged"] and isfinite(residual) and residual <= tol):
                    raise RuntimeError(
                        f"Temporal block {phase} did not converge ({context}): "
                        f"relative residual={residual:.6g}, tolerance={tol:.6g}, "
                        f"iterations={info['iterations']}. Fit stopped; inspect solver "
                        "diagnostics before increasing the iteration budget."
                    )
    return result


def checkpoint_preconditioner(config):
    """Older checkpoints used diagonal CG; new ones preserve solver identity."""
    return validate_preconditioner(config.get("preconditioner", "diagonal"),
        arch=config["architecture"], mode=config["mode"],
        estimator=config.get("estimator", "joint_cg"))
