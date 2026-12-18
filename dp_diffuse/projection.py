"""Token sampling law: the largest public/private mixture inside the Renyi budget (Eq. 2-3).

For every masked position the public and private predictions p_pub, p_priv are mixed,

    q(lambda) = (1 - lambda) * p_pub + lambda * p_priv,

and lambda is the largest value in [0, 1] with
    max{ D_alpha(q || p_pub), D_alpha(p_pub || q) } <= ceiling      (ceiling = alpha * beta).
Both divergences are nondecreasing in lambda, so lambda is found by bisection. All arithmetic is
float64. The law that is returned is re-checked against the ceiling after normalisation; if any
row fails a numerical check, the rows are recomputed by an independent, strictly checked CPU
implementation (`_reference_project`) and an over-budget law is never returned.
"""
from __future__ import annotations

import math

import torch

__all__ = ['project_rows', 'mixture_laws']


# ----------------------------------------------------------------------------- fast (device) path
def _mixture(log_public, log_private, lam):
    weight = lam[:, None]
    mixed = torch.logaddexp(log_public + torch.log1p(-weight), log_private + weight.log())
    return torch.where(weight == 0, log_public, torch.where(weight == 1, log_private, mixed))


def _materialize(log_p):
    p = log_p.exp()
    p = p / p.sum(-1, keepdim=True)
    valid = (torch.isfinite(p) & (p > 0)).all(-1)
    return p, p.log(), valid


def _directions(log_q, log_public, alpha):
    a = (alpha * log_q + (1 - alpha) * log_public).logsumexp(-1) / (alpha - 1)
    b = (alpha * log_public + (1 - alpha) * log_q).logsumexp(-1) / (alpha - 1)
    valid = torch.isfinite(a) & torch.isfinite(b) & (a >= -1e-10) & (b >= -1e-10)
    return a.clamp_min(0), b.clamp_min(0), valid


def _bisect(lp, lv, ceiling, alpha, iterations):
    lo, hi = lp.new_zeros(len(lp)), lp.new_ones(len(lp))
    invalid = torch.zeros(len(lp), dtype=torch.bool, device=lp.device)
    for _ in range(iterations):
        mid = (lo + hi) / 2
        _, log_q, valid_law = _materialize(_mixture(lp, lv, mid))
        a, b, valid_rdp = _directions(log_q, lp, alpha)
        valid = valid_law & valid_rdp
        invalid |= ~valid
        feasible = valid & (torch.maximum(a, b) <= ceiling)
        lo = torch.where(feasible, mid, lo)
        hi = torch.where(feasible, hi, mid)
    return lo, invalid


# ----------------------------------------------------------------------------- checked reference
def _renyi_checked(log_p, log_q, alpha):
    d = (alpha * log_p + (1 - alpha) * log_q).logsumexp(-1) / (alpha - 1)
    if not torch.isfinite(d).all() or (d < -1e-10).any():
        raise ValueError('Invalid divergence arithmetic')
    return d.clamp_min(0)


def _materialize_checked(log_p):
    p = log_p.exp()
    p = p / p.sum(-1, keepdim=True)
    if not torch.isfinite(p).all() or (p <= 0).any():
        raise ValueError('Probability underflow/support loss; no silent smoothing')
    return p, p.log()


def _mixture_checked(log_public, log_private, lam):
    out = log_public.clone()
    full = lam == 1
    out[full] = log_private[full]
    mid = (lam > 0) & (lam < 1)
    if mid.any():
        weight = lam[mid, None]
        out[mid] = torch.logaddexp(log_public[mid] + torch.log1p(-weight), log_private[mid] + weight.log())
    return out


def _reference_project(log_public, log_private, ceiling, alpha, iterations=44):
    public, log_public = _materialize_checked(log_public)
    private, log_private = _materialize_checked(log_private)
    n = len(public)
    lam = log_public.new_zeros(n)
    if ceiling == 0:
        z = log_public.new_zeros(n)
        return public, log_public, lam, z, z.clone(), public, log_public, private, log_private
    margin = min(ceiling * .01, max(ceiling * 1e-10, 5e-13))
    target = ceiling - margin
    fwd = _renyi_checked(log_private, log_public, alpha)
    rev = _renyi_checked(log_public, log_private, alpha)
    accepted = torch.maximum(fwd, rev) <= target
    lam[accepted] = 1.
    rows = (~accepted).nonzero().flatten()
    if len(rows):
        lp, lv = log_public[rows], log_private[rows]
        lo, hi = lp.new_zeros(len(rows)), lp.new_ones(len(rows))
        for _ in range(iterations):
            mid = (lo + hi) / 2
            _, log_q = _materialize_checked(_mixture_checked(lp, lv, mid))
            a, b = _renyi_checked(log_q, lp, alpha), _renyi_checked(lp, log_q, alpha)
            feasible = torch.maximum(a, b) <= target
            lo = torch.where(feasible, mid, lo)
            hi = torch.where(feasible, hi, mid)
        lam[rows] = lo
    q, log_q = _materialize_checked(_mixture_checked(log_public, log_private, lam))
    q[lam == 0], log_q[lam == 0] = public[lam == 0], log_public[lam == 0]
    q[lam == 1], log_q[lam == 1] = private[lam == 1], log_private[lam == 1]
    fwd, rev = _renyi_checked(log_q, log_public, alpha), _renyi_checked(log_public, log_q, alpha)
    if (torch.maximum(fwd, rev) > ceiling).any():
        raise ValueError('Returned mixture exceeds the token budget')
    return q, log_q, lam, fwd, rev, public, log_public, private, log_private


# ----------------------------------------------------------------------------- public API
def project_rows(log_public, log_private, ceiling, alpha, iterations=44):
    """Mixture laws for a batch of rows (positions x vocabulary, log-probabilities, float64).

    Returns ((q, log_q, lambda, D(q||p), D(p||q), p_pub, log p_pub, p_priv, log p_priv), fallback)
    where `fallback` marks rows recomputed by the checked CPU reference.
    """
    if not math.isfinite(ceiling) or ceiling < 0:
        raise ValueError('Invalid token budget')
    if not math.isfinite(alpha) or alpha <= 1:
        raise ValueError('alpha must exceed one')
    log_public, log_private = log_public.double(), log_private.double()
    public, lp = _materialize_checked(log_public)
    private, lv = _materialize_checked(log_private)
    lam = lp.new_zeros(len(lp))
    fallback = torch.zeros(len(lp), dtype=torch.bool, device=lp.device)
    if ceiling == 0:   # exact public limit
        z = lp.new_zeros(len(lp))
        return (public, lp, lam, z, z.clone(), public, lp, private, lv), fallback
    margin = min(ceiling * .01, max(ceiling * 1e-10, 5e-13))
    target = ceiling - margin
    a, b, endpoint_valid = _directions(lv, lp, alpha)
    accepted = endpoint_valid & (torch.maximum(a, b) <= target)
    lam = torch.where(accepted, torch.ones_like(lam), lam)
    invalid = ~endpoint_valid
    rows = (~accepted).nonzero().flatten()
    if len(rows):
        lo, search_invalid = _bisect(lp[rows], lv[rows], target, alpha, iterations)
        lam[rows] = lo
        invalid[rows] |= search_invalid
    q, lq, valid_law = _materialize(_mixture(lp, lv, lam))
    zero, full = lam[:, None] == 0, lam[:, None] == 1
    q = torch.where(zero, public, torch.where(full, private, q))
    lq = torch.where(zero, lp, torch.where(full, lv, lq))
    a, b, valid_rdp = _directions(lq, lp, alpha)       # certify the law actually sampled
    invalid |= ~valid_law | ~valid_rdp | (torch.maximum(a, b) > ceiling)
    result = (q, lq, lam, a, b, public, lp, private, lv)
    if invalid.any():
        result = _reference_project(log_public.cpu(), log_private.cpu(), ceiling, alpha, iterations)
        result = tuple(t.to(lp.device) for t in result)
        fallback.fill_(True)
    return result, fallback


def mixture_laws(public_logits, private_logits, ceiling, alpha, mask_id, vocab_size):
    """Mixture laws on the device of the logits, over the tokenizer vocabulary without MASK.

    public_logits, private_logits: (positions, >= vocab_size) raw logits.
    Returns dict(token_ids, public, release, mixing_lambda, fallback).
    """
    if public_logits.shape != private_logits.shape or public_logits.ndim != 2 or len(public_logits) == 0:
        raise ValueError('Expected nonempty matching position-by-vocabulary logits')
    if not 0 <= mask_id < vocab_size <= public_logits.shape[1] or vocab_size < 2:
        raise ValueError('Invalid vocabulary support')
    if not torch.isfinite(public_logits).all() or not torch.isfinite(private_logits).all():
        raise ValueError('Model logits must be finite')
    token_ids = torch.arange(vocab_size, device=public_logits.device)
    token_ids = token_ids[token_ids != mask_id]
    lp = public_logits.double().index_select(-1, token_ids).log_softmax(-1)
    lv = private_logits.double().index_select(-1, token_ids).log_softmax(-1)
    (q, _, lam, _, _, public, _, _, _), fallback = project_rows(lp, lv, ceiling, alpha)
    return dict(token_ids=token_ids, public=public, release=q, mixing_lambda=lam, fallback=fallback)
