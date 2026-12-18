"""Find the private spans of a document and build its public version.

DP-Diffuse needs two inputs: the private document D and its public version D_pub, which is D
with the sensitive tokens removed. The guarantee is relative to D_pub: it bounds what the
output reveals about the redacted tokens, beyond what D_pub already reveals. Anything left
in D_pub is treated as public. Redact everything you need protected.

Spans can come from
  * `PrivacyFilter`: the OpenAI Privacy Filter (open weights, Apache-2.0), a local token
    classifier for 8 PII categories (people, addresses, emails, phones, URLs, dates,
    account numbers, secrets);
  * your own annotations (`Span(start, end, label)`), e.g. a gold standard or a regex;
  * both, merged.

The public version is built at the *token* level: every model token that overlaps a span is
replaced by the placeholder token "_". The two prompts therefore have exactly the same length
and differ only at the sensitive tokens, which is the adjacency the analysis assumes.
"""
from __future__ import annotations

import json
import os
import re
import warnings
from bisect import bisect_right
from dataclasses import asdict, dataclass
from typing import Iterable

__all__ = ['Span', 'PrivacyFilter', 'RegexDetector', 'merge_spans', 'mask_text', 'token_redact',
           'PRIVACY_FILTER_LABELS']

PLACEHOLDER = '_'
PRIVACY_FILTER_LABELS = ('private_person', 'private_address', 'private_email', 'private_phone',
                         'private_url', 'private_date', 'account_number', 'secret')


@dataclass(frozen=True)
class Span:
    start: int        # character offset, inclusive
    end: int          # character offset, exclusive
    label: str = 'private'
    text: str = ''
    source: str = 'user'

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(int(d['start']), int(d['end']), str(d.get('label', d.get('type', 'private'))),
                   str(d.get('text', '')), str(d.get('source', 'user')))


def merge_spans(text: str, *groups: Iterable[Span]) -> list[Span]:
    """Union of span lists: overlapping or touching spans are merged, labels joined."""
    spans = sorted((s for g in groups for s in g), key=lambda s: (s.start, s.end))
    merged: list[list] = []
    for s in spans:
        if not 0 <= s.start < s.end <= len(text):
            raise ValueError(f'Span {s} is outside the text (length {len(text)})')
        if merged and s.start <= merged[-1][1]:
            last = merged[-1]
            last[1] = max(last[1], s.end)
            last[2] |= {s.label}
            last[3] |= {s.source}
        else:
            merged.append([s.start, s.end, {s.label}, {s.source}])
    return [Span(a, b, '+'.join(sorted(lab)), text[a:b], '+'.join(sorted(src))) for a, b, lab, src in merged]


def mask_text(text: str, spans: Iterable[Span], style: str = 'label') -> str:
    """Human-readable redacted text: style='label' -> [PRIVATE_PERSON], 'underscore' -> ____."""
    out, last = [], 0
    for s in sorted(spans, key=lambda s: s.start):
        out.append(text[last:s.start])
        out.append(f'[{s.label.upper()}]' if style == 'label' else PLACEHOLDER * max(1, s.end - s.start))
        last = max(last, s.end)
    out.append(text[last:])
    return ''.join(out)


def token_redact(text: str, spans: Iterable[Span], tokenizer, placeholder: str = PLACEHOLDER):
    """Token ids of the private document and of its public version (same length).

    Every token whose characters overlap a span becomes `placeholder`. Ids are returned, not text:
    decoding a run of "_" and re-encoding would merge it into fewer tokens and break the
    equal-length layout. Needs a fast tokenizer (offset mapping).
    """
    placeholder_id = tokenizer.convert_tokens_to_ids(placeholder)
    if placeholder_id is None or placeholder_id == getattr(tokenizer, 'unk_token_id', -1):
        raise ValueError(f'Placeholder {placeholder!r} is not a single token of this tokenizer')
    enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
    private_ids = list(enc['input_ids'])
    public_ids = list(private_ids)
    bounds = sorted((s.start, s.end) for s in spans)
    starts = [b[0] for b in bounds]
    replaced = 0
    for i, (t0, t1) in enumerate(enc['offset_mapping']):
        if t0 == t1:
            continue
        j = bisect_right(starts, t1)
        while j > 0:
            j -= 1
            if bounds[j][1] > t0 and bounds[j][0] < t1:
                public_ids[i] = placeholder_id
                replaced += 1
                break
    return private_ids, public_ids, replaced


# ----------------------------------------------------------------------------- detectors
class PrivacyFilter:
    """The OpenAI Privacy Filter as a span detector (runs locally; CPU or GPU).

    Install:  pip install "opf @ git+https://github.com/openai/privacy-filter"
    The checkpoint (about 3 GB) is downloaded on first use to ~/.opf/privacy_filter, or set
    OPF_CHECKPOINT / pass `checkpoint=` to use a local copy.

    labels: keep only these categories (default: all eight, PRIVACY_FILTER_LABELS).
    moe_triton: use the filter's Triton kernels on GPU (default: try them, and fall back to plain
        PyTorch if they fail to compile, as they do with older Triton versions on new GPUs).
    """

    def __init__(self, device: str = 'cpu', labels: Iterable[str] | None = None, checkpoint: str | None = None,
                 decode_mode: str = 'viterbi', moe_triton: bool | None = None):
        if moe_triton is not None:
            os.environ['OPF_MOE_TRITON'] = '1' if moe_triton else '0'
        self.device = device
        try:
            from opf import OPF
        except ImportError:
            try:
                from opf._api import OPF
            except ImportError as e:
                raise ImportError('The OpenAI Privacy Filter is not installed: '
                                  'pip install "opf @ git+https://github.com/openai/privacy-filter"') from e
        kw = dict(device=device, output_mode='typed', decode_mode=decode_mode)
        if checkpoint:
            kw['model'] = checkpoint
        self._opf = OPF(**kw)
        self.labels = set(labels) if labels is not None else set(PRIVACY_FILTER_LABELS)
        unknown = self.labels - set(PRIVACY_FILTER_LABELS)
        if unknown:
            raise ValueError(f'Unknown privacy filter labels {sorted(unknown)}; known: {PRIVACY_FILTER_LABELS}')

    def __call__(self, text: str) -> list[Span]:
        try:
            result = self._opf.redact(text)
        except RuntimeError as e:
            if self.device == 'cpu' or os.environ.get('OPF_MOE_TRITON') == '0':
                raise
            warnings.warn(f'Privacy Filter Triton kernels failed ({str(e).splitlines()[0]}); '
                          'using the PyTorch kernels instead (OPF_MOE_TRITON=0)')
            os.environ['OPF_MOE_TRITON'] = '0'
            result = self._opf.redact(text)
        spans = []
        for s in result.detected_spans:
            d = s.to_dict() if hasattr(s, 'to_dict') else (asdict(s) if hasattr(s, '__dataclass_fields__') else dict(s))
            if d['label'] in self.labels:
                spans.append(Span(int(d['start']), int(d['end']), d['label'], text[int(d['start']):int(d['end'])],
                                  'privacy_filter'))
        return spans


class RegexDetector:
    """Spans from regular expressions, e.g. {'case_number': r'\\b\\d{3,6}/\\d{2}\\b'}."""

    def __init__(self, patterns: dict[str, str]):
        self.patterns = {label: re.compile(p) for label, p in patterns.items()}

    def __call__(self, text: str) -> list[Span]:
        return [Span(m.start(), m.end(), label, m.group(0), 'regex')
                for label, rx in self.patterns.items() for m in rx.finditer(text) if m.end() > m.start()]


def load_spans(path) -> list[Span]:
    """Spans from a JSON file: a list of {start, end, label?} or {"spans": [...]}."""
    data = json.loads(open(path).read())
    if isinstance(data, dict):
        data = data.get('spans', data.get('sensitive_spans', []))
    return [Span.from_dict(d) for d in data]
