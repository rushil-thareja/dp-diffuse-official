"""Privacy accountant: the document-level certificate of DP-Diffuse (Theorem 1 of the paper).

Every drafted token is drawn from a mixture q with a symmetric order-alpha Renyi bound of
alpha * beta to the public law (Lemma 1). Choosing which k positions to commit costs extra,
because the selection score uses the mixture. A step with m eligible positions costs the
smaller of

    Prop. 1 (all candidates)        r1 = m * alpha * beta + min(eta * D, alpha * eta^2 * D^2 / 8)
    Prop. 2 (committed candidates)  r2 = k * alpha * beta + (2 alpha - 1) / (alpha - 1) * (kappa + eta / 2)

where D = Delta_{alpha,beta} is the sensitivity of the selection score (Lemma 2). A step that
can only choose one set (m == k) costs m * alpha * beta.

The number of eligible positions depends on the run, so each step is charged for the largest
number it can have: the *public envelope* (B, B-k, ..., k) per block of B positions. The sum
over the envelope is the Renyi-DP bound rho of the whole trajectory, converted to (eps, delta).

Nothing here needs a GPU or a model: certificates can be computed before running anything.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

__all__ = ['Certificate', 'certify', 'solve_beta', 'envelope', 'delta_alpha_beta', 'step_rdp', 'conversion', 'compose']


# ----------------------------------------------------------------------------- building blocks
def bernoulli_renyi(a, b, alpha):
    """Symmetric order-alpha Renyi divergence between Ber(a) and Ber(b)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)

    def one(p, q):
        with np.errstate(divide='ignore', invalid='ignore'):
            t1 = np.where(p > 0, alpha * np.log(p) + (1 - alpha) * np.log(q), -np.inf)
            t2 = np.where(p < 1, alpha * np.log1p(-p) + (1 - alpha) * np.log1p(-q), -np.inf)
        return np.logaddexp(t1, t2) / (alpha - 1)

    return np.maximum(one(a, b), one(b, a))


def _widest_b(a, bound, alpha, iterations=100):
    """Largest b >= a with symmetric divergence <= bound (vectorised bisection)."""
    lo, hi = a.copy(), np.ones_like(a)
    for _ in range(iterations):
        mid = (lo + hi) / 2
        ok = bernoulli_renyi(a, mid, alpha) <= bound
        lo, hi = np.where(ok, mid, lo), np.where(ok, hi, mid)
    return lo


def delta_alpha_beta(alpha: float, beta: float) -> float:
    """Delta_{alpha,beta}: the largest |q(v) - p(v)| allowed by the token bound (Lemma 2).

    Computed numerically (grid + two zoomed refinements), rounded up slightly and capped by the
    Pinsker bound sqrt(alpha*beta/2) and by 1. At alpha = 2 it matches the closed form
    sqrt((e^{2 beta} - 1) / (e^{2 beta} + 3)).
    """
    if not math.isfinite(alpha) or alpha <= 1:
        raise ValueError('alpha must exceed one')
    if not math.isfinite(beta) or beta < 0:
        raise ValueError('beta must be finite and nonnegative')
    if beta == 0:
        return 0.
    bound = alpha * beta
    pinsker = math.sqrt(bound / 2)
    lo, hi, best = 1e-12, 1 - 1e-12, 0.
    for _ in range(3):
        a = np.linspace(lo, hi, 4001)
        gap = _widest_b(a, bound, alpha) - a
        i = int(gap.argmax())
        best = max(best, float(gap[i]))
        width = (hi - lo) / 4000
        lo, hi = max(1e-12, a[i] - 2 * width), min(1 - 1e-12, a[i] + 2 * width)
    return min(1., pinsker, best * (1 + 1e-9) + 1e-12)


def scheduler_rdp(alpha: float, eta: float, delta: float) -> float:
    """Lemma 3: cost of one position selection, min of the pure-DP and bounded-range bounds."""
    return min(eta * delta, alpha * eta ** 2 * delta ** 2 / 8)


def step_rdp(m, k, alpha, beta, eta, kappa, delta=None, allow_prop2=True):
    """Cost r_t of one step with m eligible positions and k commits. Returns (cost, rule)."""
    if not 1 <= k <= m:
        raise ValueError('Require 1 <= k <= m')
    token = alpha * beta
    if m == k:
        return m * token, 'forced'
    if delta is None:
        delta = delta_alpha_beta(alpha, beta)
    r1 = m * token + scheduler_rdp(alpha, eta, delta)
    if not allow_prop2:
        return r1, 'prop1_all_candidates'
    r2 = k * token + (2 * alpha - 1) / (alpha - 1) * (kappa + eta / 2)
    return (r1, 'prop1_all_candidates') if r1 <= r2 else (r2, 'prop2_committed')


def conversion(alpha: float, delta: float) -> float:
    """RDP -> (eps, delta) offset (Balle et al. 2020): eps = rho + conversion(alpha, delta)."""
    if not math.isfinite(alpha) or alpha <= 1 or not 0 < delta < 1:
        raise ValueError('Require finite alpha > 1 and 0 < delta < 1')
    return (-math.log(delta) - math.log(alpha)) / (alpha - 1) + math.log1p(-1 / alpha)


def envelope(gen_length: int, block_length: int, k: int) -> list[int]:
    """Public envelope m_t = B - k((t-1) mod B/k): the most eligible positions step t can have."""
    if k < 1 or block_length % k or gen_length % block_length:
        raise ValueError(f'need k | block_length | gen_length (got k={k}, B={block_length}, L={gen_length})')
    return list(range(block_length, 0, -k)) * (gen_length // block_length)


# ----------------------------------------------------------------------------- the certificate
@dataclass(frozen=True)
class Certificate:
    """(epsilon, delta)-DP certificate for releasing the full decoding trajectory of one document."""
    epsilon: float
    delta: float
    rho: float                 # Renyi-DP bound at order alpha (sum over the envelope)
    alpha: float
    beta: float
    eta: float
    kappa: float
    commit_k: int
    gen_length: int
    block_length: int
    delta_alpha_beta: float    # sensitivity of the selection score
    token_part: float          # part of rho paid for drafted tokens
    selection_part: float      # part of rho paid for choosing positions
    steps_prop1: int
    steps_prop2: int
    steps_forced: int
    prop2_allowed: bool        # False for models whose EOS rule is covered by Prop. 1 only (Dream)
    exact_public: bool         # beta == 0: output does not depend on the private document at all

    @property
    def max_steps(self) -> int:
        return self.steps_prop1 + self.steps_prop2 + self.steps_forced

    def to_dict(self) -> dict:
        return asdict(self)

    def __str__(self) -> str:
        if self.exact_public:
            return 'epsilon = 0 (public only: the output never sees the private document)'
        return (f'({self.epsilon:,.1f}, {self.delta:g})-DP for the full trajectory '
                f'[beta={self.beta:g}, eta={self.eta:g}, kappa={self.kappa:g}, k={self.commit_k}, '
                f'L={self.gen_length}, alpha={self.alpha:g}]')


def certify(beta: float, eta: float, *, kappa: float = 10., commit_k: int = 2, gen_length: int = 896,
            block_length: int = 64, alpha: float = 2., delta: float = 1e-6,
            allow_prop2: bool = True) -> Certificate:
    """Document-level (epsilon, delta) for one release (Theorem 1).

    beta  token budget (each drafted token is within alpha*beta of the public law, both directions)
    eta   selection weight (how strongly private confidence steers which positions are committed)
    kappa public weight in the selection (paid for only under Prop. 2)
    allow_prop2=False charges every non-forced step with Prop. 1; use it for decoders whose
    late-EOS rule reads unselected candidates (the Dream decoder), as in the paper.
    """
    for name, value in (('beta', beta), ('eta', eta), ('kappa', kappa)):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f'{name} must be finite and nonnegative')
    env = envelope(gen_length, block_length, commit_k)
    d = delta_alpha_beta(alpha, beta)
    steps = [step_rdp(m, min(commit_k, m), alpha, beta, eta, kappa, d, allow_prop2) for m in env]
    rho = math.fsum(cost for cost, _ in steps)
    token = math.fsum(min(commit_k, m) * alpha * beta if rule == 'prop2_committed' else m * alpha * beta
                      for m, (_, rule) in zip(env, steps))
    exact_public = beta == 0
    eps = 0. if exact_public else max(0., rho + conversion(alpha, delta))
    count = lambda rule: sum(r == rule for _, r in steps)  # noqa: E731
    return Certificate(epsilon=eps, delta=delta, rho=rho, alpha=alpha, beta=float(beta), eta=float(eta),
                       kappa=float(kappa), commit_k=commit_k, gen_length=gen_length, block_length=block_length,
                       delta_alpha_beta=d, token_part=token, selection_part=rho - token,
                       steps_prop1=count('prop1_all_candidates'), steps_prop2=count('prop2_committed'),
                       steps_forced=count('forced'), prop2_allowed=allow_prop2, exact_public=exact_public)


def compose(certificates: list[Certificate], delta: float | None = None) -> float:
    """Epsilon for releasing several trajectories about the same private data (e.g. the chunks of a
    long document): Renyi bounds add up, then one conversion. All certificates must share alpha."""
    if not certificates:
        return 0.
    alpha = certificates[0].alpha
    if any(c.alpha != alpha for c in certificates):
        raise ValueError('compose needs a common Renyi order')
    if all(c.exact_public for c in certificates):
        return 0.
    delta = certificates[0].delta if delta is None else delta
    return max(0., math.fsum(c.rho for c in certificates) + conversion(alpha, delta))


def solve_beta(target_epsilon: float, eta: float, *, tol: float = 1e-3, **kw) -> float:
    """Largest beta whose certificate is at most `target_epsilon` for the given eta (and kw of certify).

    epsilon is nondecreasing in beta, so this is a bisection. Raises if even beta -> 0 exceeds the
    target (the selection cost of eta alone is too high); lower eta then.
    """
    if certify(1e-12, eta, **kw).epsilon > target_epsilon:
        raise ValueError(f'eta = {eta} alone costs more than epsilon = {target_epsilon}; lower eta')
    lo, hi = 0., 1.
    while certify(hi, eta, **kw).epsilon <= target_epsilon:
        lo, hi = hi, hi * 4
        if hi > 1e6:
            return lo
    while hi - lo > tol * max(lo, 1e-9):
        mid = (lo + hi) / 2
        if certify(mid, eta, **kw).epsilon <= target_epsilon:
            lo = mid
        else:
            hi = mid
    return lo
