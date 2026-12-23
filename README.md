<!-- Launch video: the animated WebP plays on its own; the link opens the 720p MP4 through jsDelivr, which plays it
     with sound in the browser. jsDelivr serves files only from public repositories, and only files up to 20 MB. -->

<p align="center">
  <a href="https://cdn.jsdelivr.net/gh/rushil-thareja/dp-diffuse-official@main/assets/DP-Diffuse_launch_v3_web.mp4"><img src="assets/launch_preview.webp" alt="DP-Diffuse: launch video" width="100%"></a>
  <br>
  <a href="https://cdn.jsdelivr.net/gh/rushil-thareja/dp-diffuse-official@main/assets/DP-Diffuse_launch_v3_web.mp4">▶ Watch the launch video (2 min, with sound and subtitles)</a>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.33609"><img src="https://img.shields.io/badge/arXiv-2612.33609-b31b1b.svg" alt="arXiv:2612.33609"></a>
  <br>
  <b>Paper:</b> <a href="https://arxiv.org/abs/2612.33609">arxiv.org/abs/2612.33609</a>
</p>

<p align="center">
  <a href="#install">Install</a> ·
  <a href="#walkthrough">Walkthrough</a> ·
  <a href="#privacy-budgets">Privacy budgets</a> ·
  <a href="notebooks/">Notebooks</a> ·
  <a href="docs/">Docs</a> ·
  <a href="https://arxiv.org/abs/2612.33609">Paper</a>
</p>

<p align="center">
  Rushil Thareja · <a href="mailto:rushil.thareja@mbzuai.ac.ae">rushil.thareja@mbzuai.ac.ae</a>
</p>

DP-Diffuse rewrites a private document so it can be shared, with a provable bound (ε, δ) on how much the rewrite reveals about the parts you mark as private. It runs locally on a masked diffusion language model, LLaDA or Dream, and finds private spans with the [OpenAI Privacy Filter](https://github.com/openai/privacy-filter) or takes them from you. The guarantee covers the final text and every intermediate step of decoding.

<p align="center">
  <img src="assets/paper/method.svg" alt="One decoding step: the dLLM reads the shared canvas with the full and the redacted document, the two predictions are mixed within a privacy budget, a token is drafted per position, and an exponential mechanism selects which positions to commit" width="100%">
</p>

## Install

```bash
git clone https://github.com/rushil-thareja/dp-diffuse-official
cd dp-diffuse-official
pip install -e ".[filter]"      # the package and the OpenAI Privacy Filter
```

Python 3.10 or later. Paraphrasing needs a GPU with bfloat16 and about 20 GB of memory; finding spans and computing ε run on a CPU. Tested with PyTorch 2.7 and transformers 4.52.

## Walkthrough

**1. Load a model.** It is downloaded from the Hugging Face Hub on first use.

```python
from dp_diffuse import DPDiffuse, Span

dp = DPDiffuse.from_pretrained("llada")      # or "dream"
```

**2. Take a document.** The repository has a sample judgment of the European Court of Human Rights.

```python
text = open("examples/echr_sample.txt").read()
```

**3. Mark what is private.** The Privacy Filter finds names, contact details, account numbers and secrets. Add anything else that identifies people in your documents as character spans.

```python
spans = [Span(293, 307, "date"), Span(380, 390, "place")]    # start, end, label
```

**4. Paraphrase within a privacy budget.**

```python
result = dp.paraphrase(text, spans=spans, detect=True, preset="balanced")
```

`detect=True` runs the filter as well as using your spans. Leave `spans` out to use the filter alone.

The OpenAI Privacy Filter is built in, but any detector works: another PII model, regular expressions, or your own policy. Pass any function from text to a list of spans, `DPDiffuse.from_pretrained("llada", redactor=my_detector)`, or give the spans directly. DP-Diffuse assumes the defender, whoever runs it, knows exactly which tokens are private; the guarantee covers those spans and nothing else.

**5. Use the result.**

```python
print(result.text)             # the paraphrase, safe to share
print(result.epsilon)          # 798.8, at delta = 1e-6
print(result.redacted_text)    # the document with the protected spans marked
result.save("result.json")     # text, certificate, spans and the released trajectory
```

The same from a shell, with the canvas drawn while it is written:

```bash
dp-diffuse paraphrase examples/echr_sample.txt --preset balanced --stream
```

<p align="center">
  <img src="assets/denoise_race.gif" alt="LLaDA and Dream denoising the same private document, replayed from recorded step times" width="100%">
</p>

## Privacy budgets

A preset sets two numbers. β bounds how much private information enters each drafted token, and η how much it influences which positions are written first. Both raise ε.

| Preset | β | η | ε (LLaDA) | ε (Dream) |
|---|---:|---:|---:|---:|
| `public` | 0 | 0 | 0 | 0 |
| `strict` | 0.001 | 10 | 47 | 47 |
| `balanced` | 0.01 | 30 | 799 | 799 |
| `relaxed` | 0.1 | 75 | 10.4k | 10.4k |

`public` paraphrases the redacted text only. The ten settings of the paper are also available as `path-1` to `path-10`; `dp-diffuse presets` lists them, and `dp-diffuse epsilon --beta 0.02 --eta 40` gives ε for any other setting. ε is a worst-case bound for the whole document of up to 896 tokens.

Here is the sample judgment paraphrased at every setting, with private details that reappear in the output in red:

<p align="center">
  <img src="assets/privacy_dial_llada.gif" alt="The sample document paraphrased at twelve privacy budgets" width="100%">
</p>

In the paper, attacks that see the final text, an intermediate step or the whole trajectory stay near chance at budgets that give useful text, and DP-Diffuse is well ahead of the adapted baselines at the same attack success (mean over LLaDA and Dream):

<p align="center">
  <img src="assets/paper/tradeoff.svg" alt="Utility against attack success rate for DP-Diffuse, DP-Decoding and DP-MLM" width="100%">
</p>

## Speed

A diffusion model writes several tokens per forward pass. DP-Diffuse runs two passes per step, one with the private and one with the redacted document, and commits *k* tokens.

<p align="center">
  <img src="assets/speed_vs_k.gif" alt="Dream committing 2, 4, 8 and 16 tokens per step, replayed from recorded step times" width="100%">
</p>

On one RTX PRO 6000, over 54 documents, LLaDA takes 107 ms per token and Dream 86 ms at k = 2, the default. k = 4 halves that at some cost in quality; above 4 the text falls apart.

## Models

| Name | Checkpoint | Notes |
|---|---|---|
| `llada` | [GSAI-ML/LLaDA-8B-Instruct](https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct) | 4,096-token window |
| `dream` | [Dream-org/Dream-v0-Instruct-7B](https://huggingface.co/Dream-org/Dream-v0-Instruct-7B) | 2,048-token window |

Other masked diffusion models work with one `ModelSpec` (mask and end-of-text ids, window size); see [docs/models.md](docs/models.md). Long documents are split to fit the window, and `result.epsilon` adds up the cost of the parts.

## Good to know

- Only the spans you mark are protected. The filter alone misses dates, places, amounts and case numbers; add them yourself ([docs/redaction.md](docs/redaction.md)).
- Do not fix `seed=` outside of testing. Anyone with the seed can replay the mechanism. By default every call uses a fresh secret seed.
- Paraphrasing the same document again costs ε again.

## Learn more

| | |
|---|---|
| [notebooks/](notebooks/) | quick start, redaction, the privacy budget, trajectories and other models |
| [docs/](docs/) | how the mechanism works, how ε is computed, command line reference |
| [AGENTS.md](AGENTS.md) | a short brief for coding agents integrating the package |
| [examples/](examples/) | a quick-start script and a batch script for JSONL files |

Run the tests with `pip install -e ".[dev]" && pytest` (CPU only, about 15 s).

## Citation

```bibtex
@misc{thareja2026dpdiffuse,
  title     = {{DP-Diffuse}: Differentially Private Inference for Masked Diffusion Language Models},
  author    = {Thareja, Rushil and Wu, Yulian and Vepakomma, Praneeth and Lukas, Nils},
  year      = {2026},
  eprint    = {2612.33609},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2612.33609}
}
```

The token mixture follows [DP-Fusion](https://github.com/spotai-mbzuai/DP-Fusion-DPI). Free for research and other non-commercial use; for commercial use, contact the primary author ([LICENSE](LICENSE)). Figures in `assets/paper/` are from the paper; JetBrains Mono, used in the animations, is under the SIL Open Font License.
