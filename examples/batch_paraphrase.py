"""Paraphrase every document of a JSONL file.

Input, one JSON object per line:
    {"id": "...", "text": "...", "spans": [{"start": 0, "end": 5, "label": "person"}, ...]}
"spans" is optional; without it the OpenAI Privacy Filter finds them (add --detect to use both).

Output, one JSON object per line: id, paraphrase, epsilon, delta, number of spans, seconds.

    python examples/batch_paraphrase.py docs.jsonl out.jsonl --model llada --preset balanced
"""
import argparse
import json

from dp_diffuse import DPDiffuse, Span

p = argparse.ArgumentParser()
p.add_argument('input')
p.add_argument('output')
p.add_argument('--model', default='llada')
p.add_argument('--preset', default='balanced')
p.add_argument('--detect', action='store_true', help='run the Privacy Filter even when spans are given')
a = p.parse_args()

dp = DPDiffuse.from_pretrained(a.model)
done = set()
try:
    done = {json.loads(line)['id'] for line in open(a.output)}
except FileNotFoundError:
    pass
with open(a.input) as fin, open(a.output, 'a') as fout:
    for line in fin:
        row = json.loads(line)
        if row['id'] in done:
            continue
        spans = [Span.from_dict(s) for s in row['spans']] if 'spans' in row else None
        r = dp.paraphrase(row['text'], spans=spans, detect=True if a.detect else None, preset=a.preset)
        fout.write(json.dumps(dict(id=row['id'], paraphrase=r.text, epsilon=r.epsilon, delta=r.delta,
                                   spans=len(r.spans), seconds=round(r.seconds, 1)), ensure_ascii=False) + '\n')
        fout.flush()
        print(f'{row["id"]}: epsilon {r.epsilon:,.0f}, {r.seconds:.0f} s', flush=True)
