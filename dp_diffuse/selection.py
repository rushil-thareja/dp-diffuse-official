"""Position selection: an exponential mechanism over size-k sets of positions (Eq. 5-6).

Each candidate token y_i is scored twice: a_i = p_pub(y_i) (public confidence, free by
post-processing) and s_i = q(y_i) (mixture confidence, costs privacy). A set S of k positions is
drawn with

    P(S)  proportional to  exp( kappa * mean_{i in S} a_i  +  (eta / 2) * mean_{i in S} s_i ).

Two exact samplers of the same law:
  * `EnumeratedLaw` lists all C(m, k) sets. Used for k <= 2: it is the sampler that produced the
    paper's runs, so the random stream (and therefore the output for a given seed) is reproduced.
  * `ProductLaw` uses that the law is product form, P(S) = prod_{i in S} w_i / e_k(w) with
    log w_i = (kappa a_i + (eta/2) s_i) / k, and draws S position by position with the
    elementary-symmetric-polynomial recursion: O(m k), no enumeration. Used for k >= 3.

`late_eos` (Dream only) removes every set that would commit an end-of-sequence token after the
first unresolved position; see decoder.py.
"""
from __future__ import annotations

import math
from itertools import combinations

import torch

__all__ = ['EnumeratedLaw', 'ProductLaw', 'selection_law']


class EnumeratedLaw:
    def __init__(self, public_conf, mixture_conf, k, eta, kappa, max_subsets=100_000):
        n = len(mixture_conf)
        if not 1 <= k <= n:
            raise ValueError('Require 1 <= k <= number of eligible positions')
        if any(not math.isfinite(x) or x < 0 for x in (eta, kappa)):
            raise ValueError('Selection parameters must be finite and nonnegative')
        if math.comb(n, k) > max_subsets:
            raise ValueError(f'C({n},{k}) subsets is too many to enumerate; use ProductLaw')
        self.subsets = torch.tensor(list(combinations(range(n), k)), dtype=torch.long)
        utility = mixture_conf[self.subsets].mean(-1)
        log_base = (kappa * public_conf[self.subsets].mean(-1)).log_softmax(0)
        log_weight = log_base + (eta / 2) * utility
        log_probability = log_base.clone() if eta == 0 else log_weight - log_weight.logsumexp(0)
        self.probability = log_probability.exp()
        self.forced = len(self.subsets) == 1
        self.masked = False

    def mask_late_eos(self, token_ids, positions, eos_id):
        late = (token_ids == eos_id) & (positions > positions[0])
        if self.forced or not late.any():
            return
        keep = ~late[self.subsets].any(-1)
        if not keep.any():
            return
        p = torch.where(keep, self.probability, torch.zeros_like(self.probability))
        self.probability, self.masked = p / p.sum(), True

    def sample(self, generator):
        index = int(torch.multinomial(self.probability, 1, generator=generator))
        return self.subsets[index]


class ProductLaw:
    def __init__(self, public_conf, mixture_conf, k, eta, kappa):
        m = len(mixture_conf)
        if not 1 <= k <= m:
            raise ValueError('Require 1 <= k <= number of eligible positions')
        if any(not math.isfinite(x) or x < 0 for x in (eta, kappa)):
            raise ValueError('Selection parameters must be finite and nonnegative')
        self.log_w = (kappa * public_conf.double() + (eta / 2) * mixture_conf.double()) / k
        self.m, self.k = m, k
        self.forced = m == k
        self.masked = False
        self._build()

    def _build(self):
        m, k = self.m, self.k
        E = torch.full((m + 1, k + 1), -math.inf, dtype=torch.float64)   # E[i, j] = log e_j(w_i..w_{m-1})
        E[:, 0] = 0.
        for i in range(m - 1, -1, -1):
            E[i, 1:] = torch.logaddexp(E[i + 1, 1:], self.log_w[i] + E[i + 1, :-1])
        if not math.isfinite(float(E[0, k])):
            raise ValueError('Selection law has no mass')
        self.table = E

    def mask_late_eos(self, token_ids, positions, eos_id):
        banned = (token_ids == eos_id) & (positions > positions[0])
        if self.forced or not banned.any() or int((~banned).sum()) < self.k:
            return
        self.log_w = torch.where(banned, torch.full_like(self.log_w, -math.inf), self.log_w)
        self.masked = True
        self._build()

    def log_probability(self, subset):
        return float(self.log_w[list(subset)].sum() - self.table[0, self.k])

    def sample(self, generator):
        m, k, E, log_w = self.m, self.k, self.table, self.log_w
        if m == k:
            return torch.arange(m)
        u = torch.rand(m, generator=generator, dtype=torch.float64)
        rows, need = [], k
        for i in range(m):
            if need == 0:
                break
            if m - i == need:
                rows.extend(range(i, m))
                break
            if float(u[i]) < math.exp(float(log_w[i] + E[i + 1, need - 1] - E[i, need])):
                rows.append(i)
                need -= 1
        return torch.tensor(rows, dtype=torch.long)


def selection_law(public_conf, mixture_conf, k, eta, kappa, commit_k):
    """The sampler used by the decoder: enumeration when commit_k <= 2 (paper setting), else product form."""
    cls = EnumeratedLaw if commit_k <= 2 else ProductLaw
    return cls(public_conf, mixture_conf, k, eta, kappa)
