"""DP-Diffuse: differentially private inference for masked diffusion language models.

    from dp_diffuse import DPDiffuse
    dp = DPDiffuse.from_pretrained('llada')
    result = dp.paraphrase(open('doc.txt').read(), preset='balanced')
    print(result.text, result.epsilon)

Lower-level pieces: `certify` (epsilon without a GPU), `PrivacyFilter` / `Span` (redaction),
`decode` (the mechanism on prompts you build yourself), `register_model` (other dLLMs).
"""
from .accountant import Certificate, certify, compose, solve_beta
from .decoder import DecodeConfig, Trajectory, decode, new_seed
from .models import MODELS, DiffusionLM, ModelSpec, get_spec, load_tokenizer, register_model
from .pipeline import DPDiffuse, Result
from .presets import ALIASES, PRESETS, resolve_preset
from .prompts import PARAPHRASE, Instruction, build_prompts
from .redaction import PrivacyFilter, RegexDetector, Span, mask_text, merge_spans, token_redact

__version__ = '1.0.0'

__all__ = ['DPDiffuse', 'Result', 'certify', 'compose', 'solve_beta', 'load_tokenizer', 'Certificate', 'DecodeConfig', 'Trajectory', 'decode',
           'new_seed', 'MODELS', 'ModelSpec', 'DiffusionLM', 'get_spec', 'register_model', 'PRESETS', 'ALIASES',
           'resolve_preset', 'PARAPHRASE', 'Instruction', 'build_prompts', 'PrivacyFilter', 'RegexDetector', 'Span',
           'mask_text', 'merge_spans', 'token_redact']
