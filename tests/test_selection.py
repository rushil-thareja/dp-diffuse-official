"""Both samplers draw from the same law; the late-EOS mask removes exactly the right sets."""
import math
from itertools import combinations

import torch

from dp_diffuse.selection import EnumeratedLaw, ProductLaw


def _scores(m, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(m, generator=g, dtype=torch.float64), torch.rand(m, generator=g, dtype=torch.float64)


def test_product_matches_enumeration():
    a, s = _scores(9)
    for k in (1, 2, 3, 4):
        enum, prod = EnumeratedLaw(a, s, k, 30., 10.), ProductLaw(a, s, k, 30., 10.)
        for subset, p in zip(enum.subsets.tolist(), enum.probability.tolist()):
            assert abs(math.exp(prod.log_probability(subset)) - p) < 1e-12


def test_product_sampling_frequencies():
    a, s = _scores(6, 1)
    law = ProductLaw(a, s, 2, 20., 5.)
    g = torch.Generator().manual_seed(0)
    counts = {}
    n = 20000
    for _ in range(n):
        key = tuple(law.sample(g).tolist())
        counts[key] = counts.get(key, 0) + 1
    for subset in combinations(range(6), 2):
        p = math.exp(law.log_probability(subset))
        assert abs(counts.get(subset, 0) / n - p) < 4 * math.sqrt(p * (1 - p) / n) + 1e-3


def test_late_eos_mask():
    a, s = _scores(5, 2)
    tokens, positions = torch.tensor([7, 0, 7, 7, 0]), torch.arange(10, 15)
    for law in (EnumeratedLaw(a, s, 2, 10., 10.), ProductLaw(a, s, 2, 10., 10.)):
        law.mask_late_eos(tokens, positions, eos_id=0)
        assert law.masked
        g = torch.Generator().manual_seed(0)
        for _ in range(200):
            rows = law.sample(g).tolist()
            assert 1 not in rows and 4 not in rows


def test_eta_zero_is_public_only():
    a, s1 = _scores(6, 3)
    _, s2 = _scores(6, 4)
    assert torch.equal(EnumeratedLaw(a, s1, 2, 0., 10.).probability, EnumeratedLaw(a, s2, 2, 0., 10.).probability)
