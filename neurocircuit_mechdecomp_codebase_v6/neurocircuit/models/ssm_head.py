from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


def exact_zoh_discretize(
    A_c: torch.Tensor,
    B_c: torch.Tensor,
    dt: float,
    *,
    method: str = "solve",
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Zero-order-hold discretization of dx/dt = A_c x + B_c u.

    `solve` computes A_d = exp(A_c dt) and B_d = A_c^{-1}(A_d-I)B_c,
    avoiding a matrix exponential twice the state dimension. `augmented` uses
    the exact block-matrix exponential and is retained as a robust reference.
    """
    if dt <= 0:
        raise ValueError("tr_seconds must be > 0")
    if method not in {"solve", "augmented"}:
        raise ValueError("method must be 'solve' or 'augmented'")

    n = A_c.shape[0]
    if method == "solve":
        A_d = torch.matrix_exp(A_c * float(dt))
        eye = torch.eye(n, device=A_c.device, dtype=A_c.dtype)
        rhs = (A_d - eye) @ B_c
        try:
            B_d = torch.linalg.solve(A_c, rhs)
            return A_d, B_d
        except RuntimeError:
            # Rare ill-conditioning fallback.
            method = "augmented"

    m = B_c.shape[1]
    aug = torch.zeros((n + m, n + m), device=A_c.device, dtype=A_c.dtype)
    aug[:n, :n] = A_c
    aug[:n, n:] = B_c
    exp_aug = torch.matrix_exp(aug * float(dt))
    return exp_aug[:n, :n], exp_aug[:n, n:]


class LinearSSM(nn.Module):
    """
    Linear state-space dynamics with legacy and portable parameterizations.

    Recommended portable mode:
      parameterization='continuous'
      continuous_stability_mode='diagonal_dominant'

    The diagonal-dominant construction guarantees continuous-time stability by
    design and avoids an eigendecomposition/projection at every optimizer step.
    It can also enforce the anatomical graph directly on A_c.
    """

    def __init__(
        self,
        n_regions: int,
        rank_B: int = 3,
        parameterization: str = "discrete",
        initial_state: str = "first_observation",
        continuous_stability_margin: float = 1e-3,
        continuous_stability_mode: str = "projected",
        discretization_method: str = "solve",
        n_cortical_regions: int = 0,
        cortical_low_rank_rank: int = 0,
        input_coupling: str = "low_rank",
        global_low_rank_rank: int = 0,
        observation_reliability: bool = False,
    ):
        super().__init__()
        if parameterization not in {"discrete", "continuous"}:
            raise ValueError("parameterization must be 'discrete' or 'continuous'")
        if initial_state not in {"first_observation", "zero"}:
            raise ValueError("initial_state must be 'first_observation' or 'zero'")
        if continuous_stability_mode not in {"projected", "diagonal_dominant"}:
            raise ValueError("unknown continuous_stability_mode")

        if input_coupling not in {"low_rank", "diagonal", "identity"}:
            raise ValueError("unknown input_coupling")
        self.input_coupling = input_coupling
        self.n = int(n_regions)
        self.parameterization = parameterization
        self.initial_state = initial_state
        self.continuous_stability_margin = float(continuous_stability_margin)
        self.continuous_stability_mode = continuous_stability_mode
        self.discretization_method = discretization_method
        self.n_cortical_regions = int(n_cortical_regions)
        self.cortical_low_rank_rank = int(cortical_low_rank_rank)
        if self.n_cortical_regions < 0 or self.n_cortical_regions > self.n:
            raise ValueError("n_cortical_regions must be in [0,n_regions]")
        self.global_low_rank_rank = int(global_low_rank_rank)
        if self.cortical_low_rank_rank < 0 or self.global_low_rank_rank < 0:
            raise ValueError("low-rank ranks must be >= 0")
        if (self.cortical_low_rank_rank or self.global_low_rank_rank) and (
            parameterization != "continuous" or continuous_stability_mode != "diagonal_dominant"
        ):
            raise ValueError(
                "cortical low-rank dynamics are supported in the recommended "
                "continuous + diagonal_dominant SSM mode"
            )

        if parameterization == "discrete":
            self.A = nn.Parameter(0.01 * torch.randn(n_regions, n_regions))
            self.register_parameter("A_c", None)
            self.register_parameter("A_offdiag", None)
            self.register_parameter("decay_raw", None)
        elif continuous_stability_mode == "projected":
            A0 = 0.01 * torch.randn(n_regions, n_regions)
            A0 = A0 - 0.20 * torch.eye(n_regions)
            self.A_c = nn.Parameter(A0)
            self.register_parameter("A", None)
            self.register_parameter("A_offdiag", None)
            self.register_parameter("decay_raw", None)
        else:
            # Off-diagonal couplings plus guaranteed negative diagonal.
            self.A_offdiag = nn.Parameter(0.01 * torch.randn(n_regions, n_regions))
            self.decay_raw = nn.Parameter(torch.full((n_regions,), -1.5))
            self.register_parameter("A", None)
            self.register_parameter("A_c", None)

        if self.cortical_low_rank_rank > 0:
            nc = self.n_cortical_regions
            rc = self.cortical_low_rank_rank
            self.cortical_U = nn.Parameter(0.005 * torch.randn(nc, rc))
            self.cortical_V = nn.Parameter(0.005 * torch.randn(nc, rc))
        else:
            self.register_parameter("cortical_U", None)
            self.register_parameter("cortical_V", None)

        if self.global_low_rank_rank > 0:
            # Shared component over all regions. Column 0 of V starts as the global
            # mean and U starts at zero, so A_c is unchanged at initialization and no
            # draw from the global RNG is made (other parameters initialize as before).
            # Further columns use a fixed local generator.
            rg = self.global_low_rank_rank
            V0 = torch.randn(n_regions, rg, generator=torch.Generator().manual_seed(0))
            V0 = V0 / V0.norm(dim=0, keepdim=True)
            V0[:, 0] = 1.0 / n_regions ** 0.5
            self.global_U = nn.Parameter(torch.zeros(n_regions, rg))
            self.global_V = nn.Parameter(V0)
        else:
            self.register_parameter("global_U", None)
            self.register_parameter("global_V", None)

        # Observation noise ("nugget"): if each observed frame is the state plus white
        # noise with signal fraction r, the best one-step prediction from it uses r * y.
        # r is per region and independent of TR, so it transfers across TRs. Starts at
        # sigmoid(2) = 0.88 so that typical values (~0.6) are reachable in a short run.
        self.observation_reliability = bool(observation_reliability)
        if self.observation_reliability:
            self.reliability_raw = nn.Parameter(torch.full((n_regions,), 2.0))
        else:
            self.register_parameter("reliability_raw", None)

        if input_coupling == "diagonal":
            # Positive effective input sensitivity; initialized near 0.1.
            self.gain_raw = nn.Parameter(torch.full((n_regions,), -2.2521685))
            self.register_parameter("U", None)
            self.register_parameter("V", None)
        elif input_coupling == "identity":
            # Persistent effective kernels already include input scale.
            self.register_parameter("U", None)
            self.register_parameter("V", None)
            self.register_parameter("gain_raw", None)
        else:
            self.U = nn.Parameter(0.01 * torch.randn(n_regions, rank_B))
            self.V = nn.Parameter(0.01 * torch.randn(n_regions, rank_B))
            self.register_parameter("gain_raw", None)

    def input_matrix(self) -> torch.Tensor:
        """Direct input map (continuous B_c or legacy discrete B)."""
        if self.input_coupling == "diagonal":
            return torch.diag(F.softplus(self.gain_raw))
        if self.input_coupling == "identity":
            ref = next(self.parameters())
            return torch.eye(self.n,dtype=ref.dtype,device=ref.device)
        return self.U @ self.V.T

    def _mask_with_diagonal(self, dynamics_mask: torch.Tensor | None, device) -> torch.Tensor | None:
        if dynamics_mask is None:
            return None
        if dynamics_mask.shape != (self.n, self.n):
            raise ValueError("dynamics_mask must be [R_src,R_tgt]")
        # A rows are target, columns source, hence transpose graph convention.
        m = dynamics_mask.to(device=device, dtype=torch.bool).T.clone()
        idx = torch.arange(self.n, device=device)
        m[idx, idx] = True
        return m

    def effective_A_continuous(self, dynamics_mask: torch.Tensor | None = None) -> torch.Tensor:
        if self.parameterization != "continuous":
            raise ValueError("only defined for continuous parameterization")

        if self.continuous_stability_mode == "projected":
            A = self.A_c
            m = self._mask_with_diagonal(dynamics_mask, A.device)
            if m is not None:
                A = A * m.to(A.dtype)
            # Differentiable stability shift; no in-place eig projection.
            max_real = torch.linalg.eigvals(A).real.max()
            shift = torch.clamp(
                max_real + self.continuous_stability_margin,
                min=0.0,
            )
            eye = torch.eye(self.n, device=A.device, dtype=A.dtype)
            return A - shift * eye

        raw = self.A_offdiag
        eye_bool = torch.eye(self.n, device=raw.device, dtype=torch.bool)
        off = raw.masked_fill(eye_bool, 0.0)
        m = self._mask_with_diagonal(dynamics_mask, raw.device)
        if m is not None:
            off = off * (m & ~eye_bool).to(off.dtype)

        # Distributed cortex->cortex background dynamics are represented by a
        # low-rank block rather than 9,900 independently estimated edges. This
        # term is deliberately separate from the sparse anatomical mask and
        # from Transformer routing.
        if self.cortical_low_rank_rank > 0:
            nc = self.n_cortical_regions
            cblock = self.cortical_U @ self.cortical_V.T
            ceye = torch.eye(nc, device=raw.device, dtype=torch.bool)
            cblock = cblock.masked_fill(ceye, 0.0)
            off = off.clone()
            off[:nc, :nc] = off[:nc, :nc] + cblock
        if self.global_low_rank_rank > 0:
            off = off + self.global_low_rank_matrix()

        # Strict row diagonal dominance with negative diagonal guarantees all
        # Gershgorin discs lie in the open left half-plane, including the
        # low-rank cortical contribution.
        row_abs = off.abs().sum(dim=1)
        extra_decay = F.softplus(self.decay_raw) + self.continuous_stability_margin
        diag = -(row_abs + extra_decay)
        return off + torch.diag(diag)


    def cortical_low_rank_matrix(self) -> torch.Tensor | None:
        """Return the directed cortical background A block before diagonal stabilization."""
        if self.cortical_low_rank_rank <= 0:
            return None
        block = self.cortical_U @ self.cortical_V.T
        eye = torch.eye(
            self.n_cortical_regions, device=block.device, dtype=torch.bool
        )
        return block.masked_fill(eye, 0.0)

    def global_low_rank_matrix(self) -> torch.Tensor | None:
        """Return the shared all-region A component (target x source) before diagonal
        stabilization; like the cortical block, it bypasses the anatomical mask."""
        if self.global_low_rank_rank <= 0:
            return None
        block = self.global_U @ self.global_V.T
        eye = torch.eye(self.n, device=block.device, dtype=torch.bool)
        return block.masked_fill(eye, 0.0)

    @torch.no_grad()
    def initialize_self_decay_(
        self,
        rates: torch.Tensor,
        dynamics_mask: torch.Tensor | None = None,
        coupling_fraction: float = 0.0,
    ) -> None:
        """Set each region's continuous self-decay (-A_c[r, r]) to rates[r].

        By default A_c's diagonal is minus the summed |couplings| plus a constant, so the
        initial decay mostly reflects how many masked sources a region has. Here each
        region's masked couplings are rescaled to sum (in |.|) to coupling_fraction *
        rates[r] (0 starts them at zero; the random pattern is kept otherwise) and
        decay_raw supplies the rest. Diagonal-dominant continuous mode only.
        """
        if self.parameterization != "continuous" or self.continuous_stability_mode != "diagonal_dominant":
            raise ValueError("self-decay initialization requires continuous + diagonal_dominant")
        if not 0.0 <= coupling_fraction < 1.0:
            raise ValueError("coupling_fraction must be in [0, 1)")
        rates = torch.as_tensor(rates, dtype=self.decay_raw.dtype, device=self.decay_raw.device)
        if rates.shape != (self.n,) or not torch.all(torch.isfinite(rates)) or torch.any(rates <= 0):
            raise ValueError("rates must be a positive finite vector of length n_regions")
        eye = torch.eye(self.n, dtype=torch.bool, device=rates.device)
        m = self._mask_with_diagonal(dynamics_mask, rates.device)
        allowed = ~eye if m is None else (m & ~eye)
        row = (self.A_offdiag.abs() * allowed).sum(1)
        scale = torch.where(row > 0, coupling_fraction * rates / row.clamp_min(1e-12), torch.zeros_like(row))
        self.A_offdiag.mul_(scale[:, None])
        A = self.effective_A_continuous(dynamics_mask)
        coupling = (A - torch.diag(torch.diagonal(A))).abs().sum(1)
        extra = (rates - coupling - self.continuous_stability_margin).clamp_min(1e-4)
        self.decay_raw.copy_(torch.log(torch.expm1(extra)))  # inverse softplus

    def reliability(self) -> torch.Tensor | None:
        """Per-region signal fraction r in (0,1) of observed frames, or None if off."""
        if not self.observation_reliability:
            return None
        return torch.sigmoid(self.reliability_raw)

    def stability_project_(self, rho_max: float = 0.98):
        """Legacy discrete projection only; portable stable-by-design mode needs none."""
        if self.parameterization != "discrete":
            return
        with torch.no_grad():
            rho = torch.linalg.eigvals(self.A).abs().max().real
            if rho > rho_max:
                self.A.mul_(rho_max / (rho + 1e-8))

    def continuous_matrices(
        self,
        dynamics_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.parameterization != "continuous":
            raise ValueError("continuous_matrices requires continuous parameterization")
        A_c = self.effective_A_continuous(dynamics_mask=dynamics_mask)
        B_c = self.input_matrix()
        return A_c, B_c

    def step_matrices(
        self,
        tr_seconds: float | None = None,
        dynamics_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.parameterization == "discrete":
            self.stability_project_()
            A = self.A
            m = self._mask_with_diagonal(dynamics_mask, A.device)
            if m is not None:
                A = A * m.to(A.dtype)
            return A, self.input_matrix()

        if tr_seconds is None:
            raise ValueError("continuous SSM requires tr_seconds")
        A_c, B_c = self.continuous_matrices(dynamics_mask=dynamics_mask)
        return exact_zoh_discretize(
            A_c,
            B_c,
            float(tr_seconds),
            method=self.discretization_method,
        )

    def _initial_x(self, y: torch.Tensor) -> torch.Tensor:
        if self.initial_state == "zero":
            return torch.zeros_like(y[:, :, 0])
        return y[:, :, 0]

    def transition_prediction(
        self,
        x: torch.Tensor,
        *,
        u: torch.Tensor | None,
        tr_seconds: float | None,
        dynamics_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict x[:, :, 1:] from x[:, :, :-1] and optional drive u.

        With observation_reliability, the previous frame is shrunk by r before the
        transition (the drive is unchanged)."""
        A_d, B_d = self.step_matrices(tr_seconds, dynamics_mask=dynamics_mask)
        prev = x[:, :, :-1]
        if self.observation_reliability:
            prev = prev * self.reliability()[None, :, None]
        pred = prev.transpose(1, 2) @ A_d.T
        if u is not None:
            if u.shape != x.shape:
                raise ValueError("u must match x shape [B,R,T]")
            pred = pred + (u[:, :, :-1].transpose(1, 2) @ B_d.T)
        return pred.transpose(1, 2)

    def forward(
        self,
        y: torch.Tensor,
        u: torch.Tensor | None = None,
        tr_seconds: float | None = None,
        dynamics_mask: torch.Tensor | None = None,
    ) -> dict:
        Bsz, R, T = y.shape
        A_step, B_step = self.step_matrices(tr_seconds, dynamics_mask=dynamics_mask)

        x = torch.zeros((Bsz, R, T), device=y.device, dtype=y.dtype)
        x[:, :, 0] = self._initial_x(y)
        for t in range(T - 1):
            inp = (
                torch.zeros((Bsz, R), device=y.device, dtype=y.dtype)
                if u is None
                else u[:, :, t]
            )
            x[:, :, t + 1] = (x[:, :, t] @ A_step.T) + (inp @ B_step.T)

        out = {"x_hat": x, "A_d": A_step, "B_d": B_step}
        if self.parameterization == "discrete":
            out.update(
                {
                    "A": A_step,
                    "B": self.input_matrix(),
                    "legacy_spectral_radius": torch.linalg.eigvals(A_step).abs().max().real,
                }
            )
            return out

        A_c, B_c = self.continuous_matrices(dynamics_mask=dynamics_mask)
        eig_c = torch.linalg.eigvals(A_c)
        max_real = eig_c.real.max()
        decay = torch.where(
            max_real < 0,
            -1.0 / max_real,
            torch.full_like(max_real, float("inf")),
        )
        out.update(
            {
                "A": A_c,
                "B": B_c,
                "A_c": A_c,
                "B_c": B_c,
                "stability_margin_per_second": -max_real,
                "slowest_decay_seconds": decay,
                "tr_seconds": float(tr_seconds),
            }
        )
        return out
