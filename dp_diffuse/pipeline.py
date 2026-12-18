"""High-level API: text in, differentially private paraphrase out.

    from dp_diffuse import DPDiffuse

    dp = DPDiffuse.from_pretrained('llada')                  # or 'dream', or a registered ModelSpec
    result = dp.paraphrase(text, preset='balanced')         # spans from the OpenAI Privacy Filter
    print(result.text, result.epsilon)

Spans can also be given directly (`spans=[Span(start, end, label), ...]`), combined with the
privacy filter (`detect=True` + `spans=`), or produced by any callable `text -> list[Span]`.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable, Iterable

from .accountant import Certificate, certify, compose
from .decoder import DecodeConfig, Trajectory, decode
from .models import DiffusionLM, ModelSpec, get_spec
from .presets import resolve_preset
from .prompts import PARAPHRASE, Instruction, build_prompts
from .redaction import PrivacyFilter, Span, mask_text, merge_spans, token_redact

__all__ = ['DPDiffuse', 'Result']


@dataclass
class Result:
    text: str                          # the private paraphrase (safe to release)
    epsilon: float                     # certified epsilon for this release (all chunks)
    delta: float
    certificate: Certificate           # per chunk
    spans: list[Span]                  # what was treated as private
    redacted_text: str                 # human-readable public version
    trajectories: list[Trajectory] = field(default_factory=list)
    chunks: list[str] = field(default_factory=list)
    model: str = ''
    settings: dict = field(default_factory=dict)

    @property
    def seconds(self) -> float:
        return sum(t.seconds for t in self.trajectories)

    @property
    def tokens(self) -> int:
        return sum(len(t.token_ids) for t in self.trajectories)

    def to_dict(self, trajectory: bool = False) -> dict:
        d = dict(text=self.text, epsilon=self.epsilon, delta=self.delta, model=self.model, settings=self.settings,
                 certificate=self.certificate.to_dict(), redacted_text=self.redacted_text,
                 spans=[s.to_dict() for s in self.spans], chunks=len(self.chunks), seconds=self.seconds,
                 tokens=self.tokens)
        if trajectory:
            d['trajectories'] = [t.to_dict() for t in self.trajectories]
        return d

    def save(self, path, trajectory: bool = True):
        with open(path, 'w') as f:
            json.dump(self.to_dict(trajectory), f, indent=1, ensure_ascii=False)


class DPDiffuse:
    def __init__(self, lm: DiffusionLM, redactor: Callable[[str], list[Span]] | None = None,
                 instruction: Instruction = PARAPHRASE):
        self.lm = lm
        self._redactor = redactor
        self.instruction = instruction

    @classmethod
    def from_pretrained(cls, model: str | ModelSpec = 'llada', device: str = 'cuda', forward: str = 'auto',
                        redactor: Callable[[str], list[Span]] | None = None, **spec_overrides) -> 'DPDiffuse':
        """Load a masked diffusion LM by name ('llada', 'dream'), repo id, or ModelSpec."""
        return cls(DiffusionLM(get_spec(model, **spec_overrides), device=device, forward=forward), redactor)

    # --------------------------------------------------------------------- redaction
    @property
    def redactor(self):
        if self._redactor is None:
            self._redactor = PrivacyFilter(device='cpu')
        return self._redactor

    def find_spans(self, text: str, spans: Iterable[Span] | None = None, detect: bool | None = None) -> list[Span]:
        """Spans to protect: given spans, detected spans, or both (detect=None: detect only if none given)."""
        given = [s if isinstance(s, Span) else Span.from_dict(s) for s in (spans or [])]
        if detect is None:
            detect = not given
        found = self.redactor(text) if detect else []
        return merge_spans(text, given, found)

    def max_document_tokens(self, gen_length: int = 896) -> int:
        tok = self.lm.tokenizer
        from .prompts import prompt_shell
        head, tail = prompt_shell(tok, self.instruction)
        return self.lm.spec.context - gen_length - len(head) - len(tail)

    # --------------------------------------------------------------------- generation
    def paraphrase(self, text: str, *, spans: Iterable[Span] | None = None, detect: bool | None = None,
                   preset: str | None = 'balanced', beta: float | None = None, eta: float | None = None,
                   kappa: float = 10., commit_k: int = 2, gen_length: int = 896, block_length: int = 64,
                   seed: int | None = None, chunk: bool = True,
                   on_step: Callable | None = None) -> Result:
        """Differentially private paraphrase of `text`.

        Privacy is set by a preset name (see dp_diffuse.PRESETS) or by beta and eta directly.
        Long documents are split at paragraph or sentence boundaries into chunks that fit the
        model window; each chunk is one release and the epsilons compose (Renyi bounds add up).
        """
        beta, eta = resolve_preset(preset, beta, eta)
        spans = self.find_spans(text, spans, detect)
        pieces = self._chunks(text, spans, gen_length) if chunk else [(0, len(text))]
        config = DecodeConfig(beta=beta, eta=eta, kappa=kappa, commit_k=commit_k, gen_length=gen_length,
                              block_length=block_length, seed=seed)
        cert = certify(beta, eta, kappa=kappa, commit_k=commit_k, gen_length=gen_length,
                       block_length=block_length, allow_prop2=not self.lm.spec.eos_rules)
        trajectories, outputs = [], []
        for i, (a, b) in enumerate(pieces):
            local = [Span(max(s.start, a) - a, min(s.end, b) - a, s.label) for s in spans if s.end > a and s.start < b]
            private_ids, public_ids, _ = token_redact(text[a:b], local, self.lm.tokenizer)
            private_prompt, public_prompt = build_prompts(self.lm.tokenizer, private_ids, public_ids, self.instruction)
            if seed is not None:
                config.seed = seed + i
            step_cb = (lambda s, cv, ev, i=i: on_step(i, s, cv, ev)) if on_step else None
            t = decode(self.lm, private_prompt, public_prompt, config, on_step=step_cb)
            trajectories.append(t)
            outputs.append(t.text.strip())
        eps = compose([cert] * len(pieces))
        return Result(text='\n\n'.join(outputs), epsilon=eps, delta=cert.delta, certificate=cert, spans=spans,
                      redacted_text=mask_text(text, spans), trajectories=trajectories,
                      chunks=[text[a:b] for a, b in pieces], model=self.lm.spec.name,
                      settings=dict(preset=preset, beta=beta, eta=eta, kappa=kappa, commit_k=commit_k,
                                    gen_length=gen_length, block_length=block_length))

    def _chunks(self, text: str, spans: list[Span], gen_length: int) -> list[tuple[int, int]]:
        """Character ranges that fit the window, cut at paragraph/sentence ends outside any span."""
        budget = self.max_document_tokens(gen_length)
        if budget < 64:
            raise ValueError(f'The {self.lm.spec.name} window leaves {budget} tokens for the document; '
                             'use a shorter gen_length')
        tok = self.lm.tokenizer
        n_tokens = lambda s: len(tok(s, add_special_tokens=False)['input_ids'])  # noqa: E731
        if n_tokens(text) <= budget:
            return [(0, len(text))]
        inside = lambda i: any(s.start < i < s.end for s in spans)  # noqa: E731
        cuts = sorted({i + 1 for i, ch in enumerate(text) if ch == '\n'} |
                      {i + 2 for i in range(len(text) - 1) if text[i] in '.!?' and text[i + 1] == ' '})
        cuts = [c for c in cuts if 0 < c < len(text) and not inside(c)] + [len(text)]
        pieces, start, last_ok = [], 0, None
        for c in cuts:
            if n_tokens(text[start:c]) <= budget:
                last_ok = c
                continue
            if last_ok is None or last_ok == start:
                raise ValueError('A single sentence is longer than the model window allows; split the text yourself')
            pieces.append((start, last_ok))
            start = last_ok
            last_ok = c if n_tokens(text[start:c]) <= budget else None
            if last_ok is None:
                raise ValueError('A single sentence is longer than the model window allows; split the text yourself')
        if start < len(text):
            pieces.append((start, len(text)))
        return pieces
