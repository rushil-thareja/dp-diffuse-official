"""The full decoding loop on a toy model (CPU): releases are consistent and the public limit is exact."""
import hashlib

import torch

from dp_diffuse.decoder import DecodeConfig, decode, eligibility
from dp_diffuse.models import ModelSpec

V, MASK, EOS = 40, 39, 0


class ToyLM:
    spec = ModelSpec(name='toy', repo_id='toy', family='generic', mask_id=MASK, mask_token='<m>', eos_id=EOS,
                     context=4096, shift_logits=False, full_attention_arg=False)
    mask_id, eos_id, vocab_size = MASK, EOS, V

    def logits(self, prompts, canvas, positions):
        out = []
        for p in prompts:
            h = int(hashlib.sha256(str((p, canvas.tolist())).encode()).hexdigest()[:8], 16)
            g = torch.Generator().manual_seed(h)
            x = torch.randn(len(positions), V + 3, generator=g) * 2
            x[:, EOS] -= 4 * (positions < 100)        # EOS unlikely early
            out.append(x)
        return torch.stack(out)

    def decode(self, ids, skip_special_tokens=True):
        return ' '.join(map(str, ids))


def test_trajectory_replays():
    lm, pub, priv = ToyLM(), [1, 2, 3, 1], [1, 2, 9, 1]
    t = decode(lm, priv, pub, DecodeConfig(beta=0.1, eta=30, gen_length=128, seed=7))
    assert t.steps == len(t.events) and t.canvas_at(t.steps) == t.canvas_ids
    assert all(len(e['positions']) <= 2 for e in t.events)
    positions = [p for e in t.events for p in e['positions']]
    assert len(positions) == len(set(positions))


def test_public_limit_ignores_private_prompt():
    lm, pub = ToyLM(), [1, 2, 3, 1]
    a = decode(lm, [5, 6, 7, 8], pub, DecodeConfig(beta=0, eta=30, gen_length=64, seed=3))
    b = decode(lm, [9, 9, 9, 9], pub, DecodeConfig(beta=0, eta=30, gen_length=64, seed=3))
    assert a.events == b.events


def test_seed_reproducible_and_k4():
    lm = ToyLM()
    cfg = lambda k: DecodeConfig(beta=0.05, eta=20, commit_k=k, gen_length=128, seed=11)  # noqa: E731
    assert decode(lm, [1, 5], [1, 2], cfg(2)).events == decode(lm, [1, 5], [1, 2], cfg(2)).events
    t = decode(lm, [1, 5], [1, 2], cfg(4))
    assert all(len(e['positions']) <= 4 for e in t.events)


def test_eligibility_blocks():
    canvas = torch.full((128,), MASK)
    pos, _ = eligibility(canvas, MASK, EOS, 64)
    assert pos.tolist() == list(range(64))
    canvas[:64] = 5
    canvas[70] = EOS
    pos, boundary = eligibility(canvas, MASK, EOS, 64)
    assert pos.tolist() == list(range(64, 70)) + [] and boundary == 70
