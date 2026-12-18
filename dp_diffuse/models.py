"""Masked diffusion language models: what differs between them, in one place.

The mechanism only needs, for every masked canvas position, the model's predictive law given
(prompt, canvas). Models differ in token ids, tokenizer class, forward signature, context window,
and whether the logit at index i predicts token i (LLaDA) or token i+1 (Dream, which is
initialised from an autoregressive model). A new model is one `ModelSpec`.

Two forward paths, same logits:
  * `fast`  re-runs the model's own layers so the LM head is applied only at the positions that
            are read (64 of ~2,000 rows). Implemented for LLaDA and Dream; this is the forward of
            the paper's runs, checked bit-identical to the full forward.
  * `full`  calls model(ids) and keeps the rows needed. Works for any Hugging Face masked
            diffusion LM with bidirectional attention. Uses more memory.

Weights come from the Hugging Face Hub at the pinned revision, or from a local folder: set
DP_DIFFUSE_MODELS=/path/to/checkpoints and keep each model in a subfolder named like the repo
(e.g. /path/to/checkpoints/LLaDA-8B-Instruct).
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

import torch
import torch.nn.functional as F

__all__ = ['ModelSpec', 'MODELS', 'register_model', 'get_spec', 'DiffusionLM', 'load_tokenizer']


@dataclass(frozen=True)
class ModelSpec:
    name: str                    # short name used on the command line
    repo_id: str                 # Hugging Face id (or a local path)
    family: str                  # 'llada' | 'dream' | 'generic' (selects the fast forward and EOS rules)
    mask_id: int
    mask_token: str
    eos_id: int
    context: int                 # trained window: prompt + canvas must fit
    shift_logits: bool           # logits[:, i] predicts token i+1 (AR-initialised models)
    full_attention_arg: bool     # forward(ids, 'full', None) selects bidirectional attention
    tokenizer_class: str = ''    # transformers class name; '' = AutoTokenizer(trust_remote_code=True)
    eos_rules: bool = False      # Dream's two EOS rules (see decoder.py); certificate uses Prop. 1 only
    tested: bool = False         # used in the paper's experiments
    notes: str = ''
    revision: str | None = field(default=None, compare=False)   # Hugging Face commit (ignored for local paths)


MODELS: dict[str, ModelSpec] = {
    'llada': ModelSpec(
        name='llada', repo_id='GSAI-ML/LLaDA-8B-Instruct', family='llada',
        mask_id=126336, mask_token='<|mdm_mask|>', eos_id=126081, context=4096,
        shift_logits=False, full_attention_arg=False, tested=True,
        revision='08b83a6feb34df1a6011b80c3c00c7563e963b07',
        notes='LLaDA-8B-Instruct, trained from scratch as a masked diffusion LM.'),
    'dream': ModelSpec(
        name='dream', repo_id='Dream-org/Dream-v0-Instruct-7B', family='dream',
        mask_id=151666, mask_token='<|mask|>', eos_id=151643, context=2048,
        shift_logits=True, full_attention_arg=True, tokenizer_class='Qwen2TokenizerFast',
        eos_rules=True, tested=True, revision='05334cb9faaf763692dcf9d8737c642be2b2a6ae',
        notes='Dream-v0-Instruct-7B, adapted from an autoregressive LM. The fast Qwen2 tokenizer '
              'gives the same ids and chat template and provides the offsets needed for redaction.'),
}


def register_model(spec: ModelSpec) -> ModelSpec:
    """Add a model so it can be used by name (`DPDiffuse.from_pretrained(spec.name)`)."""
    MODELS[spec.name] = spec
    return spec


def get_spec(model: str | ModelSpec, **overrides) -> ModelSpec:
    """A registered spec by name, or by repo id / local path of a registered model."""
    if isinstance(model, ModelSpec):
        return replace(model, **overrides) if overrides else model
    if model in MODELS:
        spec = MODELS[model]
    else:
        matches = [s for s in MODELS.values() if s.repo_id == model or str(model).rstrip('/').endswith(s.repo_id.split('/')[-1])]
        if not matches:
            raise ValueError(f'Unknown model {model!r}. Known: {sorted(MODELS)}. '
                             'For a local copy pass repo_id=<path> with a known name, or register a ModelSpec.')
        spec = replace(matches[0], repo_id=str(model))
    return replace(spec, **overrides) if overrides else spec


# ----------------------------------------------------------------------------- loading
def _source(spec: ModelSpec) -> tuple[str, dict]:
    """Where to load from: $DP_DIFFUSE_MODELS/<repo name> if it exists, else the repo id (pinned revision)."""
    local_root = os.environ.get('DP_DIFFUSE_MODELS')
    if local_root and (Path(local_root) / spec.repo_id.split('/')[-1]).is_dir():
        return str(Path(local_root) / spec.repo_id.split('/')[-1]), {}
    if Path(spec.repo_id).exists() or not spec.revision:
        return spec.repo_id, {}
    return spec.repo_id, {'revision': spec.revision}


def load_tokenizer(spec: ModelSpec | str):
    """The model's tokenizer alone (no weights), checked against the spec."""
    import transformers
    spec = get_spec(spec)
    source, kw = _source(spec)
    if spec.tokenizer_class:
        tok = getattr(transformers, spec.tokenizer_class).from_pretrained(source, **kw)
    else:
        tok = transformers.AutoTokenizer.from_pretrained(source, trust_remote_code=True, **kw)
    if tok.eos_token_id != spec.eos_id or tok.convert_ids_to_tokens(spec.mask_id) != spec.mask_token:
        raise ValueError(f'Tokenizer of {spec.repo_id} does not match the {spec.name!r} spec '
                         f'(eos {tok.eos_token_id} vs {spec.eos_id}, mask token at {spec.mask_id})')
    return tok


class DiffusionLM:
    """A loaded masked diffusion LM: tokenizer, model, and `logits(prompts, canvas, positions)`."""

    def __init__(self, spec: ModelSpec, device: str = 'cuda', forward: str = 'auto', dtype=torch.bfloat16):
        import transformers
        if forward not in ('auto', 'fast', 'full'):
            raise ValueError("forward must be 'auto', 'fast' or 'full'")
        self.spec = spec
        self.device = torch.device(device)
        self.tokenizer = load_tokenizer(spec)
        source, kw = _source(spec)
        self.model = transformers.AutoModel.from_pretrained(
            source, torch_dtype=dtype, device_map={'': self.device}, trust_remote_code=True, **kw).eval()
        self.vocab_size = len(self.tokenizer)
        self.mask_id, self.eos_id = spec.mask_id, spec.eos_id
        if forward == 'auto':
            forward = 'fast' if spec.family in ('llada', 'dream') else 'full'
        if forward == 'fast' and spec.family not in ('llada', 'dream'):
            raise ValueError("forward='fast' is implemented for the llada and dream families only")
        self.forward = forward
        self._fast = _FastForward(spec, self.model) if forward == 'fast' else None

    @torch.inference_mode()
    def logits(self, prompts: list[list[int]], canvas: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Float32 logits (len(prompts), len(positions), V) of the canvas `positions`.

        All prompts must have the same length (public and private prompts always do)."""
        L0 = len(prompts[0])
        if any(len(p) != L0 for p in prompts):
            raise ValueError('Prompts must have equal length')
        ids = torch.tensor([p + canvas.tolist() for p in prompts], device=self.device)
        rows = L0 + positions.to(self.device) - int(self.spec.shift_logits)
        if self._fast is not None:
            return self._fast.run(ids, rows).float()
        out = self.model(ids, 'full', None) if self.spec.full_attention_arg else self.model(ids)
        return out.logits[:, rows].float()

    def decode(self, ids, skip_special_tokens=True) -> str:
        return self.tokenizer.decode([int(i) for i in ids], skip_special_tokens=skip_special_tokens)


class _FastForward:
    """The model's own layers, run by hand so the LM head is applied only at the rows read."""

    def __init__(self, spec, model):
        self.family = spec.family
        if self.family == 'llada':
            tr = model.model.transformer
            self.embed, self.blocks, self.norm, self.head = tr.wte, list(tr.blocks), tr.ln_f, tr.ff_out
            sin, cos = self.blocks[0].rotary_emb.get_rotary_embedding(spec.context, tr.wte.weight.device)
            self.rope_sin, self.rope_cos = sin, cos
            cfg = model.model.config
            self.n_heads, self.n_kv = cfg.n_heads, cfg.effective_n_kv_heads
        else:  # dream
            base = model.model
            self.embed, self.blocks, self.norm, self.head = base.embed_tokens, list(base.layers), base.norm, model.lm_head
            self.rotary = base.rotary_emb
            self.apply_rope = sys.modules[type(model).__module__].apply_rotary_pos_emb
            self.n_heads, self.n_kv = model.config.num_attention_heads, model.config.num_key_value_heads

    @torch.inference_mode()
    def run(self, ids, out_rows):
        x = self.embed(ids)
        B, T, _ = x.shape
        pos = torch.arange(T, device=ids.device)
        if self.family == 'dream':
            cos, sin = self.rotary(x, pos[None])
        for blk in self.blocks:
            if self.family == 'llada':
                h = blk.attn_norm(x)
                q, k, v = blk.q_proj(h), blk.k_proj(h), blk.v_proj(h)
                hd = q.shape[-1] // self.n_heads
                q = q.view(B, T, self.n_heads, hd).transpose(1, 2)
                k = k.view(B, T, self.n_kv, hd).transpose(1, 2)
                v = v.view(B, T, self.n_kv, hd).transpose(1, 2)
                s, c = self.rope_sin[:, :, pos], self.rope_cos[:, :, pos]
                q = blk.rotary_emb.apply_rotary_pos_emb(s, c, q.float()).type_as(v)
                k = blk.rotary_emb.apply_rotary_pos_emb(s, c, k.float()).type_as(v)
            else:
                attn = blk.self_attn
                h = blk.input_layernorm(x)
                q, k, v = attn.q_proj(h), attn.k_proj(h), attn.v_proj(h)
                hd = attn.head_dim
                q = q.view(B, T, self.n_heads, hd).transpose(1, 2)
                k = k.view(B, T, self.n_kv, hd).transpose(1, 2)
                v = v.view(B, T, self.n_kv, hd).transpose(1, 2)
                q, k = self.apply_rope(q, k, cos, sin)
            if self.n_kv != self.n_heads:
                rep = self.n_heads // self.n_kv
                k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=False).transpose(1, 2).reshape(B, T, -1)
            if self.family == 'llada':
                x = x + blk.attn_out(a)
                h = blk.ff_norm(x)
                x = x + blk.ff_out(blk.act(blk.ff_proj(h)) * blk.up_proj(h))
            else:
                x = x + blk.self_attn.o_proj(a)
                x = x + blk.mlp(blk.post_attention_layernorm(x))
        return self.head(self.norm(x[:, out_rows]))
