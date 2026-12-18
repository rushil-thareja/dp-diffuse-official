"""Command line interface.

    dp-diffuse presets [--model dream]              privacy presets and their epsilon (no GPU)
    dp-diffuse epsilon --beta 0.01 --eta 30         certificate for any setting (no GPU)
    dp-diffuse redact doc.txt                       spans found by the OpenAI Privacy Filter
    dp-diffuse paraphrase doc.txt --model llada --preset balanced [--spans spans.json] [--stream]

Every command prints JSON with --json, so scripts and agents can parse it.
"""
from __future__ import annotations

import argparse
import json
import sys


def _read(path):
    return sys.stdin.read() if path == '-' else open(path, encoding='utf-8').read()


def _print_json(obj):
    print(json.dumps(obj, indent=1, ensure_ascii=False))


def cmd_presets(a):
    from .accountant import certify
    from .models import get_spec
    from .presets import ALIASES, PRESETS
    eos_rules = get_spec(a.model).eos_rules
    alias_of = {v: k for k, v in ALIASES.items()}
    rows = []
    for name, (beta, eta) in PRESETS.items():
        c = certify(beta, eta, kappa=a.kappa, commit_k=a.k, gen_length=a.gen_length, allow_prop2=not eos_rules)
        rows.append(dict(preset=name, alias=alias_of.get(name, ''), beta=beta, eta=eta, epsilon=c.epsilon))
    if a.json:
        return _print_json(rows)
    print(f'{"preset":10} {"alias":9} {"beta":>8} {"eta":>6} {"epsilon":>14}   (model={a.model}, k={a.k}, L={a.gen_length})')
    for r in rows:
        eps = 'none' if r['preset'] == 'private' else f'{r["epsilon"]:,.0f}'
        print(f'{r["preset"]:10} {r["alias"]:9} {r["beta"]:>8g} {r["eta"]:>6g} {eps:>14}')


def cmd_epsilon(a):
    from .accountant import certify
    c = certify(a.beta, a.eta, kappa=a.kappa, commit_k=a.k, gen_length=a.gen_length, block_length=a.block_length,
                alpha=a.alpha, delta=a.delta, allow_prop2=not a.prop1_only)
    if a.json:
        return _print_json(c.to_dict())
    print(c)
    print(f'  token sampling: {c.token_part:,.1f}   position selection: {c.selection_part:,.1f}   '
          f'(rho = {c.rho:,.1f}, Delta = {c.delta_alpha_beta:.4f})')


def _spans_arg(a):
    from .redaction import load_spans
    return load_spans(a.spans) if a.spans else None


def cmd_redact(a):
    from .redaction import PrivacyFilter, mask_text, merge_spans
    text = _read(a.file)
    labels = a.labels.split(',') if a.labels else None
    spans = merge_spans(text, PrivacyFilter(device=a.device, labels=labels)(text), _spans_arg(a) or [])
    if a.json:
        return _print_json(dict(spans=[s.to_dict() for s in spans], redacted_text=mask_text(text, spans)))
    print(mask_text(text, spans))
    print(f'\n[{len(spans)} spans]', file=sys.stderr)


def cmd_paraphrase(a):
    from .pipeline import DPDiffuse
    from .redaction import PrivacyFilter
    text = _read(a.file)
    labels = a.labels.split(',') if a.labels else None
    redactor = PrivacyFilter(device=a.filter_device, labels=labels) if (a.detect or not a.spans) else None
    dp = DPDiffuse.from_pretrained(a.model, device=a.device, redactor=redactor,
                                   **({'repo_id': a.model_path} if a.model_path else {}))
    on_step = None
    if a.stream:
        mask = dp.lm.mask_id

        def on_step(chunk, step, canvas, event):
            if step % a.stream_every:
                return
            shown = [t for t in canvas.tolist()]
            last = max(i for i, t in enumerate(shown) if t != mask) if any(t != mask for t in shown) else 0
            pieces = [dp.lm.decode([t], skip_special_tokens=False) if t != mask else '░' for t in shown[:last + 1]]
            sys.stderr.write(f'\x1b[2J\x1b[H[chunk {chunk} step {step}]\n' + ''.join(pieces) + '\n')
            sys.stderr.flush()
    r = dp.paraphrase(text, spans=_spans_arg(a), detect=True if a.detect else None, preset=a.preset,
                      beta=a.beta, eta=a.eta, kappa=a.kappa, commit_k=a.k, gen_length=a.gen_length,
                      seed=a.seed, on_step=on_step)
    if a.out:
        r.save(a.out, trajectory=True)
    if a.json:
        return _print_json(r.to_dict())
    print(r.text)
    print(f'\n[{r.model} | epsilon = {r.epsilon:,.1f}, delta = {r.delta:g} | {len(r.spans)} private spans | '
          f'{r.tokens} tokens in {r.seconds:.1f} s]', file=sys.stderr)


def main(argv=None):
    p = argparse.ArgumentParser(prog='dp-diffuse', description='Differentially private paraphrasing with masked diffusion LMs')
    sub = p.add_subparsers(dest='cmd', required=True)

    def common_budget(q):
        q.add_argument('--kappa', type=float, default=10., help='weight of public confidence in selection (default 10)')
        q.add_argument('--k', type=int, default=2, help='positions committed per step')
        q.add_argument('--gen-length', type=int, default=896, help='canvas length (multiple of 64)')
        q.add_argument('--json', action='store_true', help='machine-readable output')

    q = sub.add_parser('presets', help='list privacy presets and their epsilon')
    q.add_argument('--model', default='llada', help='Dream charges every step with Prop. 1')
    common_budget(q)
    q.set_defaults(fn=cmd_presets)

    q = sub.add_parser('epsilon', help='certified epsilon for a setting (no GPU needed)')
    q.add_argument('--beta', type=float, required=True, help='token budget per drafted position')
    q.add_argument('--eta', type=float, required=True, help='private weight in selection')
    q.add_argument('--block-length', type=int, default=64, help='positions per block (default 64)')
    q.add_argument('--alpha', type=float, default=2., help='Renyi order (default 2)')
    q.add_argument('--delta', type=float, default=1e-6, help='default 1e-6')
    q.add_argument('--prop1-only', action='store_true', help='charge every step with Prop. 1 (Dream)')
    common_budget(q)
    q.set_defaults(fn=cmd_epsilon)

    q = sub.add_parser('redact', help='find private spans with the OpenAI Privacy Filter')
    q.add_argument('file', help="text file, or '-' for stdin")
    q.add_argument('--spans', help='JSON file of extra spans [{start, end, label}]')
    q.add_argument('--labels', help='comma-separated privacy filter labels to keep')
    q.add_argument('--device', default='cpu', help='where the privacy filter runs (cpu, cuda)')
    q.add_argument('--json', action='store_true', help='machine-readable output')
    q.set_defaults(fn=cmd_redact)

    q = sub.add_parser('paraphrase', help='differentially private paraphrase of a document')
    q.add_argument('file', help="text file, or '-' for stdin")
    q.add_argument('--model', default='llada', help='llada | dream | a registered model name')
    q.add_argument('--model-path', help='local checkpoint directory for --model')
    q.add_argument('--preset', default='balanced', help='see `dp-diffuse presets` (default balanced)')
    q.add_argument('--beta', type=float, help='instead of --preset, with --eta')
    q.add_argument('--eta', type=float, help='instead of --preset, with --beta')
    q.add_argument('--spans', help='JSON file of spans to protect; skips the privacy filter unless --detect')
    q.add_argument('--detect', action='store_true', help='also run the privacy filter when --spans is given')
    q.add_argument('--labels', help='comma-separated privacy filter labels to keep')
    q.add_argument('--filter-device', default='cpu', help='where the privacy filter runs (default cpu)')
    q.add_argument('--device', default='cuda', help='where the model runs (default cuda)')
    q.add_argument('--seed', type=int, help='for reproduction only: a known seed voids the guarantee')
    q.add_argument('--out', help='save result + trajectory as JSON')
    q.add_argument('--stream', action='store_true', help='show the canvas while it is denoised (stderr)')
    q.add_argument('--stream-every', type=int, default=4, help='redraw every n steps (default 4)')
    common_budget(q)
    q.set_defaults(fn=cmd_paraphrase)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == '__main__':
    main()
