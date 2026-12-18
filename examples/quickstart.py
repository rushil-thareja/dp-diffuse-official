"""Paraphrase the sample court judgment with differential privacy.

    python examples/quickstart.py                    # LLaDA, spans from the dataset + the Privacy Filter
    python examples/quickstart.py --model dream --preset strict

Writes outputs/<model>_<preset>.json with the paraphrase, the certificate, the spans and the
released trajectory.
"""
import argparse
import json
from pathlib import Path

from dp_diffuse import DPDiffuse, Span

HERE = Path(__file__).resolve().parent

p = argparse.ArgumentParser()
p.add_argument('--model', default='llada')
p.add_argument('--preset', default='balanced')
p.add_argument('--no-filter', action='store_true', help='use only the annotated spans')
a = p.parse_args()

sample = json.loads((HERE / 'echr_sample.json').read_text())
spans = [Span.from_dict(s) for s in sample['spans']]

dp = DPDiffuse.from_pretrained(a.model)
result = dp.paraphrase(sample['text'], spans=spans, detect=not a.no_filter, preset=a.preset)

print(result.text)
print(f'\nepsilon = {result.epsilon:,.1f} (delta = {result.delta:g}), {len(result.spans)} private spans, '
      f'{result.tokens} tokens in {result.seconds:.1f} s')
out = HERE / 'outputs' / f'{a.model}_{a.preset}.json'
out.parent.mkdir(exist_ok=True)
result.save(out)
print(f'saved {out.relative_to(HERE.parent)}')
