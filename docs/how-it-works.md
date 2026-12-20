# How it works

<p align="center"><img src="../assets/paper/method.svg" alt="One decoding step" width="100%"></p>

## The setting

You have a document *D* and a set of spans in it that are private. Replacing every model token that touches a span with `_` gives the public document *D*<sub>pub</sub>. The two documents have the same number of tokens and differ only at the redacted ones. The guarantee is about this pair: whatever the private tokens were, the distribution of everything DP-Diffuse releases changes by at most a factor set by ε, except with probability δ.

Both documents go into the same paraphrasing instruction (`dp_diffuse/prompts.py`), giving two prompts of equal length, *c(D)* and *c(D*<sub>pub</sub>*)*.

## The canvas

The output is a canvas of L = 896 positions, all masked at the start, written in 14 blocks of B = 64 positions from left to right. A step works on the current block only, and only on masked positions before the first committed end-of-text token. Those are the *eligible* positions; call their number *m*.

The released object is the trajectory: the list of (position, token) pairs committed at each step. Every intermediate canvas can be rebuilt from it, so the guarantee covers what an observer sees at any point of decoding, not only the final text.

## One step

**Two forward passes.** The model reads the canvas once after the public prompt and once after the private prompt, and gives two distributions per eligible position, *p*<sub>pub</sub> and *p*<sub>priv</sub> (`DiffusionLM.logits`, `dp_diffuse/models.py`).

**Mix.** Each position gets the mixture *q* = (1 − λ) *p*<sub>pub</sub> + λ *p*<sub>priv</sub> with the largest λ ∈ [0, 1] such that the Rényi divergence of order α between *q* and *p*<sub>pub</sub>, in both directions, is at most αβ. The divergence grows with λ, so λ is found by bisection, in float64 (`projection.py`). If the private prediction is already close to the public one, λ = 1 and nothing is lost. If the two disagree about a private detail, λ stays small.

**Draft.** One token *y*<sub>i</sub> is drawn from *q* at each eligible position. Its public confidence is *a*<sub>i</sub> = *p*<sub>pub</sub>(*y*<sub>i</sub>) and its mixture confidence is *s*<sub>i</sub> = *q*(*y*<sub>i</sub>).

**Select.** k of the m drafts are committed (k = 2 by default). A subset *S* of size k is chosen with probability proportional to

  exp( κ · mean<sub>i∈S</sub> *a*<sub>i</sub> + η/2 · mean<sub>i∈S</sub> *s*<sub>i</sub> )

an exponential mechanism (`selection.py`). The first term uses only public information, so κ costs nothing. The second lets the private prediction influence the order in which positions are written, which is where most of the gain in quality comes from, and it is paid for through η. For k ≤ 2 the subsets are enumerated. For larger k a sampler that is exact for this product form is used.

**Commit.** The selected drafts are written to the canvas and the others are discarded, so the next step drafts them again from new predictions.

Decoding ends when no eligible position is left: either the canvas is full, or everything before the end-of-text token is written.

## What is released and what is not

<p align="center"><img src="../assets/paper/threat_model.svg" alt="Threat model" width="100%"></p>

Released: the committed positions and tokens of every step, and the final text. Kept inside the decoder: logits, *p*<sub>pub</sub>, *p*<sub>priv</sub>, λ, the scores, the discarded drafts, and the random seed. The adversary is assumed to know the model weights, the instruction, the decoding algorithm and *D*<sub>pub</sub>. The defender, who runs DP-Diffuse, is assumed to know exactly which tokens are private, whether from the OpenAI Privacy Filter, another PII detector or their own policy.

## Randomness

Two random streams are derived from one 62-bit seed: one draws the tokens (on the GPU), the other draws the selected positions (on the CPU). With the same seed, model, prompts and settings, the trajectory is reproduced token for token. That is useful for checking results and fatal in deployment: anyone with the seed can re-run the mechanism on candidate documents and compare. `DPDiffuse.paraphrase` draws a fresh seed for every call from the operating system, and does not return it.

## Dream

Dream was trained from an autoregressive model and tends to end its output early. Two rules, also used in the paper, keep its output usable:

- In the first block, the end-of-text token cannot be drafted. Its logit is set to the lowest logit of the row, in both the public and the private prediction, before mixing.
- A subset that would commit an end-of-text token after a position that is still masked is given probability zero.

The second rule looks at drafts that are not committed, so the cheaper of the two accounting bounds (Proposition 2, see [privacy-budget.md](privacy-budget.md)) does not apply. Dream's certificate charges every step with Proposition 1. This only changes ε at the two largest presets.

## Map of the code

| Step | Function |
|---|---|
| redaction to token level | `redaction.token_redact` |
| prompts | `prompts.build_prompts` |
| forward passes | `models.DiffusionLM.logits` |
| mixture and λ | `projection.mixture_laws` |
| selection | `selection.selection_law` |
| the loop, stopping, Dream rules | `decoder.decode` |
| the certificate | `accountant.certify` |
