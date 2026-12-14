"""Uncentered group-weighted POD and explicit source-prior Ridge transfers."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

POD_MAX_RANK = 64
POD_RELATIVE_TOLERANCE = 1e-7
RIDGE_LAMBDA = 1.0


@dataclass(frozen=True, slots=True)
class PODState:
    basis: Tensor
    singular_values: Tensor
    status: str
    record_count: int
    rank_threshold: float

    @property
    def rank(self):
        return self.basis.shape[0]


def normalized_weights(weights: Tensor, n: int) -> Tensor:
    if weights.shape != (n,) or not torch.isfinite(weights).all() or not (weights > 0).all():
        raise ValueError("POD/Ridge requires finite positive weights for every allowed record")
    return weights / weights.sum()


def _canonical_eigenspace(rows: Tensor) -> Tensor:
    """Resolve tied singular subspaces by projected coordinate axes, in order.

    This basis depends only on the subspace projector, not the SVD orientation.
    It avoids materializing a 4096-by-4096 projector.
    """
    chosen = []
    for index in range(rows.shape[1]):
        candidate = rows[:, index] @ rows
        for previous in chosen:
            candidate = candidate - (candidate @ previous) * previous
        length = torch.linalg.vector_norm(candidate)
        if length > 1e-10:
            chosen.append(candidate / length)
            if len(chosen) == rows.shape[0]:
                return torch.stack(chosen)
    raise ValueError("could not canonicalize POD singular subspace")


def fit_weighted_pod(targets: Tensor, record_weights: Tensor, masks: Tensor | None = None) -> PODState:
    """Fit only caller-supplied allowed labels, in float64, without centering.

    Caller binds record IDs and role/budget outside the numerical DTO. Invalid
    normalized decode pixels are zero; mask is never inferred from those zeros.
    """
    if targets.ndim != 2 or targets.shape[1] != 4096 or targets.shape[0] == 0:
        raise ValueError("POD targets must be nonempty [N,4096]")
    if masks is not None:
        if masks.shape != targets.shape or masks.dtype != torch.bool:
            raise ValueError("POD mask must be bool and match targets")
        targets = torch.where(masks, targets, torch.zeros_like(targets))
    if not torch.isfinite(targets).all():
        raise ValueError("non-finite valid POD label")
    weights = normalized_weights(record_weights.double(), len(targets))
    # Thin SVD is appropriate for finite K/Q subsets. Full-frame callers may
    # supply a streamed 4096-column Gram accumulator via fit_pod_from_gram.
    _, singular, vh = torch.linalg.svd(targets.double() * weights.sqrt()[:, None], full_matrices=False)
    return _finish_pod(vh, singular, len(targets), targets.dtype)


def fit_pod_from_gram(gram: Tensor, *, record_count: int, output_dtype=torch.float32) -> PODState:
    """Bounded-memory source fitting from sum(w_i*y_i*y_i.T), sum(w)=1."""
    if gram.shape != (4096, 4096) or record_count <= 0 or not torch.isfinite(gram).all():
        raise ValueError("POD Gram must be finite [4096,4096] with positive count")
    if not torch.allclose(gram, gram.T, atol=1e-10, rtol=1e-8):
        raise ValueError("POD Gram is not symmetric")
    values, vectors = torch.linalg.eigh(gram.double())
    if values.min() < -max(1e-12, float(values.abs().max()) * 1e-10):
        raise ValueError("POD Gram is not positive semidefinite")
    return _finish_pod(vectors.flip(1).T, values.flip(0).clamp_min(0).sqrt(), record_count, output_dtype)


def _finish_pod(vh: Tensor, singular: Tensor, n: int, dtype) -> PODState:
    largest = float(singular[0]) if singular.numel() else 0.
    threshold = POD_RELATIVE_TOLERANCE * largest
    rank = min(POD_MAX_RANK, n, int((singular > threshold).sum())) if largest > 0 else 0
    if rank == 0:
        return PODState(vh.new_empty((0, 4096)).to(dtype), singular[:0].to(dtype), "DEGENERATE", n, threshold)
    # Include ties straddling the rank cutoff before deterministic truncation.
    end = rank
    while end < len(singular) and torch.isclose(singular[end], singular[rank - 1], rtol=1e-12, atol=1e-14):
        end += 1
    basis = vh[:end].clone()
    start = 0
    while start < end:
        stop = start + 1
        while stop < end and torch.isclose(singular[stop], singular[start], rtol=1e-12, atol=1e-14):
            stop += 1
        if stop - start > 1:
            basis[start:stop] = _canonical_eigenspace(basis[start:stop])
        start = stop
    basis = basis[:rank]
    peak = basis.abs().argmax(1)
    sign = basis.gather(1, peak[:, None]).sign()
    basis *= torch.where(sign == 0, torch.ones_like(sign), sign)
    return PODState(basis.to(dtype), singular[:rank].to(dtype), "OK", n, threshold)


def project_ridge_prior(source_weights: Tensor, source_basis: Tensor, target_basis: Tensor) -> Tensor:
    if source_weights.ndim != 2 or source_weights.shape[1] != source_basis.shape[0]:
        raise ValueError("source Ridge weights and source basis rank mismatch")
    return source_weights @ (source_basis @ target_basis.T)


def fit_ridge(summary: Tensor, coefficients: Tensor, record_weights: Tensor,
              prior: Tensor | None = None) -> Tensor:
    """Return [1537,rank] coefficients; intercept also has lambda=1 penalty."""
    if summary.ndim != 2 or summary.shape[1] != 1536 or coefficients.ndim != 2 or len(summary) != len(coefficients) or len(summary) == 0:
        raise ValueError("Ridge requires aligned nonempty summary [N,1536] and coefficients")
    if not torch.isfinite(summary).all() or not torch.isfinite(coefficients).all():
        raise ValueError("Ridge input must be finite")
    dtype = summary.dtype
    x = torch.cat((summary.double(), summary.new_ones((len(summary), 1)).double()), 1)
    c = coefficients.double()
    w = normalized_weights(record_weights.double(), len(x))
    p = x.new_zeros((1537, c.shape[1])) if prior is None else prior.double()
    if p.shape != (1537, c.shape[1]) or not torch.isfinite(p).all():
        raise ValueError("Ridge prior must be finite [1537,rank]")
    # Woodbury dual for small Q preserves exactly the same lambda=1 objective.
    if len(x) < x.shape[1]:
        a = x * w.sqrt()[:, None]
        residual = (c - x @ p) * w.sqrt()[:, None]
        solved = torch.linalg.solve(a @ a.T + torch.eye(len(x), device=x.device, dtype=x.dtype), residual)
        return (p + a.T @ solved).to(dtype)
    gram = x.T @ (w[:, None] * x)
    rhs = x.T @ (w[:, None] * c)
    return solve_ridge_statistics(gram, rhs, prior=p).to(dtype)


def solve_ridge_statistics(gram: Tensor, rhs: Tensor, *, prior: Tensor | None = None) -> Tensor:
    """Streamed normal equations with normalized record weights, including bias."""
    if gram.shape != (1537, 1537) or rhs.ndim != 2 or rhs.shape[0] != 1537:
        raise ValueError("Ridge sufficient-statistics shapes mismatch")
    if not torch.isfinite(gram).all() or not torch.isfinite(rhs).all():
        raise ValueError("Ridge statistics must be finite")
    p = torch.zeros_like(rhs) if prior is None else prior
    if p.shape != rhs.shape or not torch.isfinite(p).all():
        raise ValueError("Ridge prior shape/non-finite mismatch")
    return torch.linalg.solve(gram.double() + torch.eye(1537, device=gram.device, dtype=torch.float64), rhs.double() + p.double())
