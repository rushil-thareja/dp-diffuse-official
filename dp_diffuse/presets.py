"""Named privacy settings: the (beta, eta) path used in the paper, with friendly aliases.

beta sets how much private information can enter each drafted token; eta sets how strongly the
mixture's confidence steers which positions are committed (this is where most utility comes
from). Both raise epsilon. The paper varies them jointly along one path of 10 settings.

epsilon below: kappa = 10, k = 2, L = 896, B = 64, alpha = 2, delta = 1e-6 (LLaDA; Dream
differs only at the two largest settings, see `dp-diffuse presets --model dream`).
"""
from __future__ import annotations

__all__ = ['PRESETS', 'ALIASES', 'resolve_preset']

#                (beta,   eta)     epsilon (LLaDA)
PRESETS: dict[str, tuple[float, float]] = {
    'public':   (0.0,    0.0),     # 0: paraphrase of the redacted text only
    'path-1':   (0.0005, 0.0),     # 27
    'path-2':   (0.001,  10.0),    # 47
    'path-3':   (0.003,  20.0),    # 166
    'path-4':   (0.01,   30.0),    # 799
    'path-5':   (0.03,   50.0),    # 3.6k
    'path-6':   (0.1,    75.0),    # 10.4k
    'path-7':   (0.3,    100.0),   # 26.8k
    'path-8':   (1.0,    150.0),   # 80.6k
    'path-9':   (3.0,    150.0),   # 110k
    'path-10':  (10.0,   150.0),   # 127k
    'private':  (1e5,    100.0),   # no meaningful guarantee: reference only
}

ALIASES = {
    'strict': 'path-2',     # eps ~ 47
    'balanced': 'path-4',   # eps ~ 800
    'relaxed': 'path-6',    # eps ~ 10k
}


def resolve_preset(preset: str | None, beta: float | None = None, eta: float | None = None) -> tuple[float, float]:
    """(beta, eta) from explicit values, else from a preset name."""
    if beta is not None or eta is not None:
        if beta is None or eta is None:
            raise ValueError('Give both beta and eta, or a preset')
        return float(beta), float(eta)
    if preset is None:
        raise ValueError('Give a preset or beta and eta')
    name = ALIASES.get(preset, preset)
    if name not in PRESETS:
        raise ValueError(f'Unknown preset {preset!r}; choose from {sorted(PRESETS) + sorted(ALIASES)}')
    return PRESETS[name]
