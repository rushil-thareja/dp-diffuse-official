"""The DP-Diffuse decoding loop (Algorithm 1 of the paper).

Each step t:
  1. eligible positions E_t: the masked positions of the current block before the first EOS;
  2. two forward passes on the same canvas: public prompt -> p_pub, private prompt -> p_priv;
  3. at each eligible position, the largest mixture q of p_pub and p_priv inside the Renyi
     budget (projection.py) and one draft token y_i ~ q;
  4. scores a_i = p_pub(y_i), s_i = q(y_i); a set of k positions is drawn by the exponential
     mechanism P(S) ~ exp(kappa A(S) + eta/2 U(S)) (selection.py);
  5. the drafts at those positions are committed, all other drafts are discarded.
Decoding stops when every position before the first EOS is committed.

Released: the trajectory, i.e. which positions were committed at each step and their tokens.
Never released: logits, laws, mixing weights, scores, unselected drafts, and the seed. The
certificate (accountant.py) covers the whole trajectory, so streaming the canvas as it is
denoised is covered too.

Dream rules (spec.eos_rules), as in the paper:
  * no EOS in the first block: at every first-block position EOS gets that row's lowest logit,
    in the public and private logits alike, before the projection;
  * no late EOS: a set that would commit an EOS after the first unresolved position gets
    probability 0. This reads unselected drafts, so it is covered by Prop. 1 only and the
    certificate for these models charges every step with Prop. 1.
"""
from __future__ import annotations

import hashlib
import secrets
import time
from dataclasses import dataclass, field
from typing import Callable

import torch

from .accountant import envelope
from .projection import mixture_laws
from .selection import selection_law

__all__ = ['DecodeConfig', 'Trajectory', 'decode', 'new_seed']


def new_seed() -> int:
    """A fresh secret seed. The seed must stay private: with it, the output is a deterministic
    function of the document and an attacker could test guesses by re-running the mechanism."""
    return secrets.randbits(62)


def _stream_seed(seed: int, name: str) -> int:
    return int.from_bytes(hashlib.sha256(f'convex-v1:{seed}:{name}'.encode()).digest()[:8], 'little') % (2 ** 63)


@dataclass
class DecodeConfig:
    beta: float                 # token budget: each draft is within alpha*beta of the public law
    eta: float                  # selection weight of the private (mixture) confidence
    kappa: float = 10.          # selection weight of the public confidence
    commit_k: int = 2           # positions committed per step
    gen_length: int = 896       # canvas length L (multiple of block_length)
    block_length: int = 64      # B: decoding goes block by block, left to right
    alpha: float = 2.           # Renyi order
    seed: int | None = None     # None -> fresh secret seed (recommended)

    def validate(self):
        envelope(self.gen_length, self.block_length, self.commit_k)
        if self.beta < 0 or self.eta < 0 or self.kappa < 0 or self.alpha <= 1:
            raise ValueError('beta, eta, kappa must be >= 0 and alpha > 1')


@dataclass
class Trajectory:
    """What DP-Diffuse releases, plus timing. `events[t]` = (positions, token_ids) committed at step t."""
    text: str
    token_ids: list[int]
    events: list[dict] = field(default_factory=list)
    canvas_ids: list[int] = field(default_factory=list)
    stopping_reason: str = ''
    steps: int = 0
    seconds: float = 0.
    forward_seconds: float = 0.
    step_seconds: list[float] = field(default_factory=list)
    mask_id: int = -1
    eos_masked_steps: int = 0

    def canvas_at(self, step: int) -> list[int]:
        """Canvas after `step` steps (0 = fully masked), rebuilt from the released events."""
        canvas = [self.mask_id] * len(self.canvas_ids)
        for e in self.events[:step]:
            for p, tok in zip(e['positions'], e['token_ids']):
                canvas[p] = tok
        return canvas

    def to_dict(self):
        return dict(text=self.text, token_ids=self.token_ids, events=self.events, canvas_ids=self.canvas_ids,
                    stopping_reason=self.stopping_reason, steps=self.steps, seconds=self.seconds,
                    forward_seconds=self.forward_seconds, step_seconds=self.step_seconds, mask_id=self.mask_id,
                    eos_masked_steps=self.eos_masked_steps)


def eligibility(canvas, mask_id, eos_id, block_length):
    eos = (canvas == eos_id).nonzero().flatten()
    boundary = int(eos[0]) if len(eos) else len(canvas)
    unresolved = ((canvas == mask_id) & (torch.arange(len(canvas)) < boundary)).nonzero().flatten()
    if not len(unresolved):
        return unresolved, boundary
    start = int(unresolved[0]) // block_length * block_length
    return unresolved[unresolved < start + block_length], boundary


def _ban_eos_first_block(pub, priv, positions, eos, block_length, mask_id, vocab_size):
    rows = (positions < block_length).nonzero().flatten()
    if not len(rows):
        return pub, priv
    rows = rows.to(pub.device)
    tokens = torch.arange(vocab_size, device=pub.device)
    tokens = tokens[tokens != mask_id]
    pub, priv = pub.float().clone(), priv.float().clone()
    pub[rows, eos] = pub[rows][:, tokens].min(-1).values
    priv[rows, eos] = priv[rows][:, tokens].min(-1).values
    return pub, priv


@torch.inference_mode()
def decode(lm, private_prompt: list[int], public_prompt: list[int], config: DecodeConfig,
           on_step: Callable[[int, torch.Tensor, dict], None] | None = None) -> Trajectory:
    """Run DP-Diffuse on one document. `lm` is a models.DiffusionLM (or anything with the same
    attributes: spec, mask_id, eos_id, vocab_size, logits(prompts, canvas, positions), decode(ids)).

    on_step(step, canvas, event) is called after every commit with the (released) canvas.
    """
    c = config
    c.validate()
    if len(private_prompt) != len(public_prompt):
        raise ValueError('Private and public prompts must have the same length')
    if len(public_prompt) + c.gen_length > lm.spec.context:
        raise ValueError(f'Prompt ({len(public_prompt)} tokens) + canvas ({c.gen_length}) exceeds the '
                         f'{lm.spec.context}-token window of {lm.spec.name}; shorten the document or the canvas')
    if lm.mask_id in public_prompt or lm.mask_id in private_prompt:
        raise ValueError('The document must not contain the mask token')
    seed = new_seed() if c.seed is None else c.seed
    env = envelope(c.gen_length, c.block_length, c.commit_k)
    ceiling = c.alpha * c.beta
    eos, mask = lm.eos_id, lm.mask_id
    private_active = c.beta > 0          # at beta = 0 the private prompt is never run
    prompts = [public_prompt, private_prompt] if private_active else [public_prompt]
    scheduler_gen = torch.Generator(device='cpu').manual_seed(_stream_seed(seed, 'scheduler'))
    release_gen = None
    canvas = torch.full((c.gen_length,), mask, dtype=torch.long)
    out = Trajectory(text='', token_ids=[], mask_id=mask)
    commits = 0
    cuda = torch.cuda.is_available()
    started = time.perf_counter()
    while True:
        t_step = time.perf_counter()
        positions, _ = eligibility(canvas, mask, eos, c.block_length)
        if not len(positions):
            reason = 'eos' if (canvas == eos).any() else 'canvas_full'
            break
        m = len(positions)
        k = min(c.commit_k, m, c.gen_length - commits)
        if out.steps >= len(env) or m > env[out.steps] or k <= 0:   # never exceed the public envelope
            reason = 'budget_limit'
            break
        # 1-2. forward passes
        t0 = time.perf_counter()
        logits = lm.logits(prompts, canvas, positions)
        pub, priv = (logits[0], logits[1]) if private_active else (logits[0], logits[0])
        if lm.spec.eos_rules:
            pub, priv = _ban_eos_first_block(pub, priv, positions, eos, c.block_length, mask, lm.vocab_size)
        if cuda and pub.is_cuda:
            torch.cuda.synchronize(pub.device)
        out.forward_seconds += time.perf_counter() - t0
        # 3. mixture laws and drafts
        laws = mixture_laws(pub, priv, ceiling, c.alpha, mask, lm.vocab_size)
        del pub, priv, logits
        if release_gen is None:
            release_gen = torch.Generator(device=laws['release'].device).manual_seed(_stream_seed(seed, 'release'))
        y = torch.multinomial(laws['release'], 1, generator=release_gen).squeeze(-1)
        mixture_conf = laws['release'].gather(1, y[:, None]).squeeze(-1).cpu()
        public_conf = laws['public'].gather(1, y[:, None]).squeeze(-1).cpu()
        drafts = laws['token_ids'][y].cpu()
        del laws
        if not (torch.isfinite(mixture_conf).all() and torch.isfinite(public_conf).all()):
            raise ValueError('Nonfinite candidate confidence')
        # 4. position selection
        law = selection_law(public_conf, mixture_conf, k, c.eta, c.kappa, c.commit_k)
        if lm.spec.eos_rules:
            law.mask_late_eos(drafts, positions, eos)
            out.eos_masked_steps += int(law.masked)
        rows = law.sample(scheduler_gen)
        # 5. commit
        chosen = positions[rows]
        if len(set(chosen.tolist())) != len(chosen) or (canvas[chosen] != mask).any():
            raise RuntimeError('Commit must resolve distinct masked positions')
        canvas = canvas.clone()
        canvas[chosen] = drafts[rows]
        commits += k
        out.steps += 1
        event = dict(positions=chosen.tolist(), token_ids=drafts[rows].tolist())
        out.events.append(event)
        out.step_seconds.append(time.perf_counter() - t_step)
        if on_step is not None:
            on_step(out.steps, canvas, event)
    _, boundary = eligibility(canvas, mask, eos, c.block_length)
    gaps = (canvas[:boundary] == mask).nonzero().flatten()
    end = min(boundary, int(gaps[0])) if len(gaps) else boundary
    out.token_ids = canvas[:end].tolist()
    out.canvas_ids = canvas.tolist()
    out.text = lm.decode(out.token_ids, skip_special_tokens=True)
    out.stopping_reason = reason
    out.seconds = time.perf_counter() - started
    return out
