"""The certificate reproduces the epsilon values of the paper (Table: privacy settings)."""
import math

import pytest

from dp_diffuse.accountant import certify, compose, delta_alpha_beta, envelope

# (beta, eta, eps LLaDA, eps Dream): the certificates stored with the paper's runs
# (printed in the paper as 27, 47, 166, 799, 3.6k, 10.4k, 26.8k, 80.6k, 110k/153k, 127k/361k)
PAPER = [
    (0.0005, 0, 27.2, 27.2), (0.001, 10, 47.4, 47.4), (0.003, 20, 166.3, 166.3), (0.01, 30, 798.8, 798.8),
    (0.03, 50, 3576.9, 3576.9), (0.1, 75, 10423.7, 10423.7), (0.3, 100, 26802.8, 26802.8),
    (1, 150, 80632.3, 80632.3), (3, 150, 110263.6, 153495.3), (10, 150, 127342.4, 360792.4)]


@pytest.mark.parametrize('beta,eta,llada,dream', PAPER)
def test_paper_table(beta, eta, llada, dream):
    assert abs(certify(beta, eta).epsilon - llada) < 0.06
    assert abs(certify(beta, eta, allow_prop2=False).epsilon - dream) < 0.06


def test_figure_split():
    c = certify(0.01, 30)
    assert round(c.token_part) == 296 and round(c.selection_part) == 491 and round(c.epsilon) == 799
    assert c.max_steps == 448 and abs(c.delta_alpha_beta - 0.0709) < 1e-3


def test_public_is_exact_zero():
    assert certify(0, 0).epsilon == 0 and certify(0, 150).epsilon == 0


def test_delta_closed_form():
    for beta in (1e-4, 0.01, 0.3, 2.):
        closed = math.sqrt((math.exp(2 * beta) - 1) / (math.exp(2 * beta) + 3))
        assert abs(delta_alpha_beta(2., beta) - closed) < 1e-6


def test_envelope_and_k():
    assert envelope(896, 64, 2)[:3] == [64, 62, 60] and len(envelope(896, 64, 2)) == 448
    assert len(envelope(896, 64, 4)) == 224
    assert certify(0.1, 75, commit_k=4).epsilon < certify(0.1, 75).epsilon
    with pytest.raises(ValueError):
        envelope(896, 64, 3)


def test_compose_chunks():
    c = certify(0.01, 30)
    assert compose([c, c]) > c.epsilon and abs(compose([c]) - c.epsilon) < 1e-9


def test_solve_beta():
    from dp_diffuse.accountant import solve_beta
    beta = solve_beta(800, 30)
    assert abs(beta - 0.01) / 0.01 < 0.01 and certify(beta, 30).epsilon <= 800
