"""Exploratory, group-relative input gain for the static CBGTC repeat model."""
from __future__ import annotations

import numpy as np

FAMILIES = ("C", "Th", "A", "H")
MIN_MASS = 1e-8


def receiver_factors(reference, session, families, *, penalty=.15):
    """Robust two-stage fit on unnormalized kernel sums [sources, targets].

    The per-source median across striatal targets anchors the scale. Conditional
    on that offset, fit one shared log gain per target by weighted L1, including
    a Laplace prior at zero. Every represented family gets equal total weight.
    The remaining edge-specific log effects reproduce supported observations.
    """
    r, s = (np.asarray(a, dtype=float) for a in (reference, session))
    families = np.asarray(families)
    if (r.ndim != 2 or s.shape != r.shape or families.shape != (len(r),)
            or not np.isin(families, FAMILIES).all() or r.shape[1] < 3
            or not np.isfinite(r).all() or not np.isfinite(s).all()
            or (r < 0).any() or (s < 0).any() or not 0 <= penalty < 1):
        raise ValueError("Invalid masses, families or neutral penalty")
    supported = (r > MIN_MASS) & (s > MIN_MASS)
    log_ratio = np.full(r.shape, np.nan)
    log_ratio[supported] = np.log(s[supported]) - np.log(r[supported])
    source = np.full(len(r), np.nan)
    for i, row in enumerate(log_ratio):
        if supported[i].sum() >= 3:
            source[i] = np.median(row[supported[i]])
    relative = log_ratio - source[:, None]
    counts = np.zeros((len(FAMILIES), r.shape[1]), dtype=int)
    medians = np.full(counts.shape, np.nan)
    estimates = np.full((1 + len(FAMILIES), r.shape[1]), np.nan)
    for j, column in enumerate(relative.T):
        groups = []
        for k, name in enumerate(FAMILIES):
            values = column[(families == name) & np.isfinite(column)]
            counts[k, j] = len(values)
            if len(values):
                medians[k, j] = np.median(values)
            groups.append(values)
        for row, omit in enumerate([-1, *range(len(groups))]):
            used = [v for k, v in enumerate(groups) if len(v) and k != omit]
            if len(used) < (3 if omit == -1 else 2):
                continue
            values = np.concatenate([*used, [0.]])
            weights = np.concatenate([*(np.full(len(v), 1. / (len(v)*len(used)))
                                       for v in used), [penalty]])
            order = np.argsort(values)
            cut = np.searchsorted(np.cumsum(weights[order]), weights.sum()/2)
            estimates[row, j] = values[order[cut]]
    gain = estimates[0]
    pathway = relative - gain
    return dict(receiver_log_gain=gain, source_log_scale=source,
                pathway_log_residual=pathway, family_log_median=medians,
                leave_family_out=estimates[1:], family_counts=counts,
                excluded_zero_or_small=~supported)


class StriatalReceiver:
    """Map the [source,target] flattened core mask onto four source classes."""

    def __init__(self, rois, routing, base_mass, penalty=.15):
        groups = np.array([r.group for r in rois])
        self.sources = np.flatnonzero(np.isin(groups, FAMILIES))
        self.targets = np.flatnonzero(groups == "S")
        self.families = groups[self.sources]
        self.penalty = penalty
        self.mask = np.asarray(routing, bool)
        if self.mask.shape != (len(groups), len(groups)) or not len(self.targets):
            raise ValueError("Invalid receiver graph")
        self.block = np.ix_(self.sources, self.targets)
        if not self.mask[self.block].all():
            raise ValueError("Expected complete CBGTC core afferent mask")
        self.reference = self.extract(base_mass)

    def extract(self, mass):
        if np.shape(mass) != (self.mask.sum(),):
            raise ValueError("Expected raw mass for each active edge")
        matrix = np.zeros(self.mask.shape)
        matrix[self.mask] = mass
        return matrix[self.block]

    def fit(self, mass):
        return receiver_factors(self.reference, self.extract(mass), self.families,
                                penalty=self.penalty)

    def multipliers(self, log_gain):
        """Unknown gains leave the group forecast unchanged at those targets."""
        if np.shape(log_gain) != self.targets.shape or np.isinf(log_gain).any():
            raise ValueError("Invalid receiver gain")
        factors = np.ones(self.mask.shape)
        factors[self.block] = np.exp(np.where(np.isnan(log_gain), 0., log_gain))
        if not np.isfinite(factors).all():
            raise ValueError("Nonfinite receiver multiplier")
        return factors


def cross_session_error(first, second):
    """Predict each family's other-day median without using it to fit gain.

    This withholds families at the decomposition stage only. Both upstream
    session fits used the full circuit. Both directions are averaged equally.
    """
    rows = []
    for k, name in enumerate(FAMILIES):
        errors = []
        for src, dst in ((first, second), (second, first)):
            pred = src["leave_family_out"][k]
            actual = dst["family_log_median"][k]
            valid = np.isfinite(pred) & np.isfinite(actual)
            if valid.any():
                errors.append((np.mean(abs(actual[valid])),
                               np.mean(abs(actual[valid] - pred[valid])),
                               valid.sum()))
        if len(errors) == 2:
            rows.append(dict(family=name, neutral_mae=float(np.mean([e[0] for e in errors])),
                             receiver_mae=float(np.mean([e[1] for e in errors])),
                             target_pairs=int(sum(e[2] for e in errors))))
    return rows
