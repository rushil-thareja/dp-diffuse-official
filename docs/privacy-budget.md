# The privacy budget

## What ε bounds

DP-Diffuse gives an (ε, δ) guarantee for one release: the whole trajectory of one paraphrase of one document, at δ = 10⁻⁶. It is a worst-case bound over all private contents the redacted spans could have held, and over all 448 steps. The values look large next to those common in training with differential privacy because they cover up to 896 generated tokens and every intermediate state. In the paper's experiments, attacks on the outputs stay near chance at the presets that give useful text.

## Where it comes from

Rényi differential privacy of order α (α = 2) adds up over steps. Each step is charged the smaller of two bounds (`accountant.step_rdp`):

- **Proposition 1** pays for every one of the m drafts and for the selection's sensitivity to them: m·αβ + min(ηΔ, αη²Δ²/8), where Δ = Δ<sub>α,β</sub> is the largest change in a mixture probability that a divergence of αβ allows.
- **Proposition 2** pays only for the k committed drafts, plus a constant for the selection: k·αβ + (2α − 1)/(α − 1)·(κ + η/2).

A step with m = k has nothing to select and costs m·αβ. The decoder may stop early, so the accountant charges the longest possible run: in every block, steps with 64, 62, …, 2 eligible positions. The sum ρ is converted to (ε, δ) with

  ε = ρ + log((α − 1)/α) − (log δ + log α)/(α − 1).

<p align="center"><img src="../assets/paper/privacy_loss.svg" alt="Privacy loss over the tokens generated, split into token sampling and position selection" width="60%"></p>

At the `balanced` preset, the token part is 296 and the selection part 491 (ρ = 786), giving ε = 798.8.

## Computing it

```bash
dp-diffuse epsilon --beta 0.01 --eta 30
dp-diffuse presets --model dream
```

```python
from dp_diffuse import certify, solve_beta, compose

certify(0.01, 30)                       # (798.8, 1e-06)-DP for the full trajectory
certify(0.01, 30, allow_prop2=False)    # how Dream is charged
solve_beta(500, eta=20)                 # largest beta within epsilon 500 at eta 20
compose([certify(0.01, 30)] * 3)        # three releases about the same document
```

## Choosing β and η

- **Start from a preset.** `strict` (ε ≈ 47), `balanced` (ε ≈ 799) and `relaxed` (ε ≈ 10.4k) are three points from the paper. `public` is the redacted baseline: it costs nothing and is what any setting should beat.
- **η matters more than β for quality.** It lets the private prediction steer which positions are filled first. With a target ε, fix η first and spend the rest on β with `solve_beta`.
- **Fewer steps cost less.** A shorter canvas (`gen_length=`) or more tokens per step (`commit_k=`) both lower ε. Above k = 4 the text degrades badly.
- **Several releases add up.** A document split into parts for a short-context model, or paraphrased twice, is several releases. `Result.epsilon` already composes the parts of one call.

## What it does not cover

- Text that is not redacted. Treat everything outside the spans as public.
- Other documents. Each document has its own budget. If the same secret appears in many documents, an adversary who sees all of their paraphrases learns more than one ε suggests.
- A known seed. See [how-it-works.md](how-it-works.md#randomness).
