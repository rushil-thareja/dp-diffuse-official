"""The mixture always respects the token budget, in both directions."""
import torch

from dp_diffuse.projection import mixture_laws, project_rows


def _renyi(lp, lq, alpha):
    return ((alpha * lp + (1 - alpha) * lq).logsumexp(-1) / (alpha - 1)).clamp_min(0)


def test_budget_respected():
    g = torch.Generator().manual_seed(0)
    pub = torch.randn(16, 500, generator=g, dtype=torch.float64) * 3
    priv = torch.randn(16, 500, generator=g, dtype=torch.float64) * 3
    for ceiling in (1e-4, 0.02, 0.2, 2.):
        (q, lq, lam, fwd, rev, _, lp, _, _), _ = project_rows(pub.log_softmax(-1), priv.log_softmax(-1), ceiling, 2.)
        assert (_renyi(lq, lp, 2.) <= ceiling).all() and (_renyi(lp, lq, 2.) <= ceiling).all()
        assert ((lam >= 0) & (lam <= 1)).all() and torch.allclose(q.sum(-1), torch.ones(16, dtype=torch.float64))
        assert (lam < 1).any()


def test_zero_budget_is_public():
    g = torch.Generator().manual_seed(1)
    pub, priv = torch.randn(4, 50, generator=g), torch.randn(4, 50, generator=g)
    laws = mixture_laws(pub, priv, 0., 2., mask_id=49, vocab_size=50)
    assert torch.equal(laws['release'], laws['public']) and (laws['mixing_lambda'] == 0).all()
    assert 49 not in laws['token_ids'].tolist()


def test_identical_inputs_full_mix():
    g = torch.Generator().manual_seed(2)
    x = torch.randn(3, 40, generator=g)
    laws = mixture_laws(x, x.clone(), 0.01, 2., mask_id=0, vocab_size=40)
    assert (laws['mixing_lambda'] == 1).all()
