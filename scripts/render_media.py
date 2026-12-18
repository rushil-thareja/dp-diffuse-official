"""Render the README images from recorded runs in assets/data/.

    python scripts/render_media.py                        # writes assets/*.gif
    python scripts/render_media.py denoise_race speed_vs_k  # only some of them

Each animation replays a real run. The denoising GIFs use the wall-clock time of every step,
recorded on one GPU with nothing else running. The privacy dial shows the recorded outputs for
the sample document. Requires Pillow and fontTools.
"""
from __future__ import annotations

import json
from pathlib import Path

from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT, FONTS = ROOT / 'assets' / 'data', ROOT / 'assets', ROOT / 'assets' / 'fonts'

# One neutral ramp, one accent, one warning colour.
BG = '#0a0c0b'
SURFACE = '#0f1311'
HAIR = '#1e2622'
PRIMARY = '#d6ded8'
SECONDARY = '#8b978f'
MUTED = '#4c5851'
ACCENT = '#39e66f'
LEAK = '#ff6b6b'
LEAK_BG = '#301214'
MASK_GLYPH = '░'

REGULAR, MEDIUM = FONTS / 'JetBrainsMono-Regular.ttf', FONTS / 'JetBrainsMono-Medium.ttf'
_CMAP = set(TTFont(REGULAR).getBestCmap())


def rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def font(size, medium=False):
    return ImageFont.truetype(str(MEDIUM if medium else REGULAR), size)


def clean(s):
    return ''.join(c if ord(c) in _CMAP or c == '\n' else '?' for c in s)


def fmt_eps(e):
    if e is None:
        return '∞'
    if e == 0:
        return '0'
    if e >= 1e5:
        return f'{e / 1e3:.0f}k'
    if e >= 1e3:
        return f'{e / 1e3:.1f}k'
    return f'{e:.0f}'


def save_gif(frames, durations, path, colors=48):
    pal = [f.quantize(colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=durations, loop=0, optimize=True, disposal=1)
    print(f'{path.relative_to(ROOT)}  {len(frames)} frames  {path.stat().st_size / 1e6:.1f} MB')


# ----------------------------------------------------------------------------- canvas model
class Replay:
    """Rebuild the canvas at any time t from the recorded commit events."""

    def __init__(self, rec):
        self.rec, self.L = rec, rec['gen_length']
        self.times = [s['t'] for s in rec['steps']]

    def at(self, t):
        n = sum(1 for x in self.times if x <= t)
        canvas, fresh = [None] * self.L, set()
        for i, s in enumerate(self.rec['steps'][:n]):
            for p, tok in zip(s['positions'], s['tokens']):
                canvas[p] = clean(tok)
            if i >= n - 2:
                fresh.update(s['positions'])
        return canvas, fresh, n, n == len(self.times)


def window(canvas, B=64, back=1):
    """Positions to show: the block being denoised and `back` blocks before it."""
    first = next((p for p, c in enumerate(canvas) if c is None), None)
    if first is None:
        first = max((p for p, c in enumerate(canvas) if c), default=0)
    blk = first // B
    return max(0, blk - back) * B, min(len(canvas), (blk + 1) * B)


def units(canvas, fresh, lo, hi, flat=False):
    """(text, colour) units for positions lo..hi; a masked position is one block glyph."""
    out = []
    for p in range(lo, hi):
        tok = canvas[p]
        if tok is None:
            out.append((MASK_GLYPH, MUTED))
        else:
            out.append((tok.replace('\n', ' ') if flat else tok, ACCENT if p in fresh else PRIMARY))
    return out


def wrap(units_, cols):
    """Monospace word wrap. Returns lines of (text, colour) runs."""
    lines, line, n = [], [], 0
    for text, col in units_:
        parts = text.split('\n')
        for j, part in enumerate(parts):
            if j:
                lines.append(line)
                line, n = [], 0
            if not part:
                continue
            if n + len(part) > cols and n:
                lines.append(line)
                line, n = [], 0
                part = part.lstrip()
            line.append((part, col))
            n += len(part)
    lines.append(line)
    return lines


def draw_lines(d, lines, x, y, f, line_h, max_lines, cw):
    for line in lines[:max_lines]:
        cx = x
        for text, col in line:
            d.text((cx, y), text, font=f, fill=rgb(col))
            cx += cw * len(text)
        y += line_h


def blocks(d, canvas, x0, y, x1, B=64):
    n = len(canvas) // B
    gap = 4
    w = (x1 - x0 - gap * (n - 1)) / n
    current = next((p // B for p, c in enumerate(canvas) if c is None), None)
    for b in range(n):
        done = sum(c is not None for c in canvas[b * B:(b + 1) * B]) / B
        bx = x0 + b * (w + gap)
        d.rectangle((bx, y, bx + w, y + 4), fill=rgb(HAIR))
        if done:
            d.rectangle((bx, y, bx + w * done, y + 4), fill=rgb(ACCENT if b == current else SECONDARY))


# ----------------------------------------------------------------------------- GIF: LLaDA vs Dream
def denoise_race(speed=4., fps=8):
    recs = [json.load(open(DATA / f'speed_{m}_k2.json')) for m in ('llada', 'dream')]
    reps = [Replay(r) for r in recs]
    W, H = 1200, 600
    f14, f16, f20 = font(14), font(16, True), font(20, True)
    cw = f14.getlength('M')
    total = max(r.times[-1] for r in reps)
    frames, durs = [], []
    for i in range(int(total / speed * fps) + 2):
        t = min(total, i * speed / fps)
        im = Image.new('RGB', (W, H), rgb(BG))
        d = ImageDraw.Draw(im)
        d.text((40, 28), 'One private document, denoised live', font=f20, fill=rgb(PRIMARY))
        d.text((W - 40, 32), f'recorded step times, {speed:g}x playback', font=f14, fill=rgb(MUTED), anchor='ra')
        d.line((40, 72, W - 40, 72), fill=rgb(HAIR))
        d.line((W // 2, 72, W // 2, H - 32), fill=rgb(HAIR))
        for j, (rep, rec) in enumerate(zip(reps, recs)):
            x0, x1 = (40, W // 2 - 28) if j == 0 else (W // 2 + 28, W - 40)
            canvas, fresh, steps, done = rep.at(t)
            clock = rep.times[-1] if done else t
            d.text((x0, 96), rec['model'], font=f16, fill=rgb(PRIMARY))
            d.text((x1, 94), f'{clock:5.1f} s', font=f20, fill=rgb(ACCENT), anchor='ra')
            tokens = sum(c is not None for c in canvas)
            d.text((x0, 124), f'step {steps:<3d}  {tokens:>3d} tokens  k = 2', font=f14, fill=rgb(SECONDARY))
            lo, hi = (0, rep.L) if done else window(canvas, back=2)
            lines = wrap(units(canvas, set() if done else fresh, lo, hi), int((x1 - x0) // cw))
            draw_lines(d, lines, x0, 164, f14, 24, 14, cw)
            blocks(d, canvas, x0, H - 76, x1)
            label = (f'done  {rec["output_tokens"]} tokens in {rep.times[-1]:.1f} s' if done
                     else f'block {min(14, (sum(c is not None for c in canvas) // 64) + 1)} of 14, left to right')
            d.text((x0, H - 60), label, font=f14, fill=rgb(ACCENT if done else MUTED))
        frames.append(im)
        durs.append(1000 // fps)
    durs[-1] = 4000
    save_gif(frames, durs, OUT / 'denoise_race.gif')


# ----------------------------------------------------------------------------- GIF: tokens per step
def speed_knob(speed=5., fps=8):
    ks = (2, 4, 8, 16)
    recs = [json.load(open(DATA / f'speed_dream_k{k}.json')) for k in ks]
    reps = [Replay(r) for r in recs]
    W, row = 1200, 148
    H = 112 + row * len(ks) + 24
    f14, f16, f20 = font(14), font(16, True), font(20, True)
    cw = f14.getlength('M')
    total = max(r.times[-1] for r in reps)
    frames, durs = [], []
    for i in range(int(total / speed * fps) + 2):
        t = min(total, i * speed / fps)
        im = Image.new('RGB', (W, H), rgb(BG))
        d = ImageDraw.Draw(im)
        d.text((40, 28), 'Tokens committed per step', font=f20, fill=rgb(PRIMARY))
        d.text((40, 60), 'Dream-v0-Instruct-7B, same document and privacy setting. A larger k is faster and pays '
               'less ε; past k = 4 the text breaks down', font=f14, fill=rgb(SECONDARY))
        d.text((W - 40, 32), f'{speed:g}x playback', font=f14, fill=rgb(MUTED), anchor='ra')
        for j, (rep, rec) in enumerate(zip(reps, recs)):
            y0 = 104 + j * row
            d.line((40, y0, W - 40, y0), fill=rgb(HAIR))
            canvas, fresh, steps, done = rep.at(t)
            clock = rep.times[-1] if done else t
            d.text((40, y0 + 20), f'k = {rec["commit_k"]}', font=f16, fill=rgb(PRIMARY))
            d.text((40, y0 + 48), f'ε {fmt_eps(rec["epsilon"])}', font=f14, fill=rgb(SECONDARY))
            d.text((40, y0 + 72), f'{rec["ms_per_token"]:.0f} ms/token', font=f14, fill=rgb(SECONDARY))
            d.text((40, y0 + 100), f'{clock:5.1f} s' + ('  done' if done else ''), font=f16, fill=rgb(ACCENT))
            x0, x1 = 240, W - 40
            if done:
                lo, hi = 0, 240
            else:
                lo, hi = window(canvas, back=1)
            lines = wrap(units(canvas, set() if done else fresh, lo, hi, flat=done), int((x1 - x0) // cw))
            if not done:
                lines = lines[-4:]
            draw_lines(d, lines, x0, y0 + 20, f14, 24, 4, cw)
            blocks(d, canvas, x0, y0 + row - 24, x1)
        frames.append(im)
        durs.append(1000 // fps)
    durs[-1] = 6000
    save_gif(frames, durs, OUT / 'speed_vs_k.gif', colors=32)


# ----------------------------------------------------------------------------- GIF: privacy dial
def privacy_dial(model='llada'):
    data = json.load(open(DATA / f'privacy_dial_{model}.json'))
    rows = data['settings']
    W, H = 1200, 800
    f12, f14, f16, f20, f28 = font(12), font(14), font(16, True), font(20, True), font(28, True)
    cw = f12.getlength('M')
    tx0, tx1 = 336, W - 40
    cols = int((tx1 - tx0) // cw)
    sx = [tx0 + k * (tx1 - tx0) / (len(rows) - 1) for k in range(len(rows))]
    frames, durs = [], []
    for idx, r in enumerate(rows):
        im = Image.new('RGB', (W, H), rgb(BG))
        d = ImageDraw.Draw(im)
        d.text((40, 28), 'One document across twelve privacy budgets', font=f20, fill=rgb(PRIMARY))
        d.text((40, 60), f'{data["model"]}, same seed at every setting. Red: private details that are not in the '
               'redacted input and reappear in the output', font=f14, fill=rgb(SECONDARY))
        d.line((40, 96, W - 40, 96), fill=rgb(HAIR))
        # budget scale
        d.line((tx0, 128, tx1, 128), fill=rgb(HAIR), width=2)
        d.line((tx0, 128, sx[idx], 128), fill=rgb(ACCENT), width=2)
        for k, rr in enumerate(rows):
            on = k == idx
            d.rectangle((sx[k] - 3, 125, sx[k] + 3, 131), fill=rgb(ACCENT if k <= idx else MUTED))
            d.text((sx[k], 140), fmt_eps(rr['epsilon']), font=f12, fill=rgb(PRIMARY if on else MUTED), anchor='ma')
        d.text((40, 120), 'ε', font=f14, fill=rgb(SECONDARY))
        # left column
        d.text((40, 184), 'certified ε', font=f14, fill=rgb(SECONDARY))
        eps = 'none' if r['preset'] == 'private' else fmt_eps(r['epsilon'])
        d.text((40, 208), eps, font=f28, fill=rgb(PRIMARY))
        sub = {'public': 'redacted text only', 'private': 'no guarantee'}.get(r['preset'], r['preset'])
        d.text((40, 252), sub, font=f14, fill=rgb(SECONDARY))
        d.text((40, 276), f'β {r["beta"]:g}  η {r["eta"]:g}', font=f14, fill=rgb(MUTED))
        n = len(r['leaked_details'])
        d.text((40, 324), 'details revealed', font=f14, fill=rgb(SECONDARY))
        d.text((40, 348), str(n), font=f28, fill=rgb(LEAK if n else ACCENT))
        y = 400
        for s in r['leaked_details'][:16]:
            d.text((40, y), (s if len(s) <= 30 else s[:29] + '…'), font=f12, fill=rgb(LEAK))
            y += 20
        if n > 16:
            d.text((40, y), f'and {n - 16} more', font=f12, fill=rgb(MUTED))
        # paraphrase with leaked spans marked
        d.line((tx0 - 20, 184, tx0 - 20, H - 40), fill=rgb(HAIR))
        text, marks = r['text'], [False] * len(r['text'])
        for a, b in r['leaked']:
            for q in range(a, min(b, len(text))):
                marks[q] = True
        y, line_h = 184, 18
        for para_start, para in _paragraphs(text):
            for seg_start, seg in _wrap_chars(para, para_start, cols):
                if y > H - 40 - line_h:
                    break
                x = tx0
                for q, ch in enumerate(seg):
                    hot = marks[seg_start + q] and ch != ' '
                    if hot:
                        d.rectangle((x, y, x + cw, y + line_h - 2), fill=rgb(LEAK_BG))
                    d.text((x, y), clean(ch), font=f12, fill=rgb(LEAK if hot else PRIMARY))
                    x += cw
                y += line_h
        frames.append(im)
        durs.append(2800 if r['preset'] in ('public', 'path-4', 'path-10', 'private') else 1800)
    save_gif(frames, durs, OUT / f'privacy_dial_{model}.gif', colors=32)


def _paragraphs(text):
    pos = 0
    for para in text.split('\n'):
        if para.strip():
            yield pos, para
        pos += len(para) + 1


def _wrap_chars(para, start, cols):
    i = 0
    while i < len(para):
        if len(para) - i <= cols:
            yield start + i, para[i:]
            return
        cut = para.rfind(' ', i, i + cols + 1)
        cut = i + cols if cut <= i else cut
        yield start + i, para[i:cut]
        i = cut + 1 if cut < len(para) and para[cut] == ' ' else cut


if __name__ == '__main__':
    import sys
    jobs = dict(privacy_dial=lambda: privacy_dial('llada'),
                denoise_race=denoise_race, speed_vs_k=speed_knob)
    for name in sys.argv[1:] or jobs:
        jobs[name]()
