# Notes for coding agents

This file is for an agent asked to use or integrate DP-Diffuse. People will find the same in the README and `docs/`.

## What the package does

Input: a document and a set of private spans (or the OpenAI Privacy Filter to find them). Output: a paraphrase, plus an (ε, δ) certificate for releasing it and its whole decoding trajectory. A GPU is needed only for the paraphrase; redaction and ε run on a CPU.

## Entry points

```python
from dp_diffuse import DPDiffuse, Span, certify

dp = DPDiffuse.from_pretrained("llada")                 # load once; about 16 GB of GPU memory
r = dp.paraphrase(text, spans=[Span(10, 24, "person")], detect=True, preset="balanced")
r.text, r.epsilon, r.delta, r.spans, r.redacted_text    # r.to_dict() / r.save(path) for JSON
certify(0.01, 30).epsilon                               # 798.8, no GPU
```

Shell: `dp-diffuse paraphrase FILE --json`, `dp-diffuse redact FILE --json`, `dp-diffuse epsilon --beta B --eta E --json`. Batches: `examples/batch_paraphrase.py IN.jsonl OUT.jsonl`.

## Rules that keep the guarantee valid

1. **Do not pass `seed=` in production.** A known seed lets anyone replay the mechanism. Seeds are for reproducing the paper and for tests.
2. **Only redacted spans are protected.** If the user cares about dates, places, amounts or case numbers, add them as spans or `RegexDetector` rules. The Privacy Filter alone finds names, contacts, account numbers and secrets.
3. **Report `result.epsilon`, not the preset's ε.** They differ when a long document is split into parts.
4. **Do not log or return what the decoder keeps private:** logits, mixtures, scores, discarded drafts. `Trajectory.events` and `Trajectory.text` are safe to release; the rest of the private state never leaves `decode`.
5. **Each paraphrase of the same document costs ε again.** Use `compose` to report the total for repeated releases.

## Choosing settings

- No requirement given: `preset="balanced"`.
- A target ε: `beta = solve_beta(target, eta=30)`, then `paraphrase(..., beta=beta, eta=30)`.
- Short documents: `gen_length=512` (a multiple of 64, at least the expected output length) lowers ε and time.
- Keep `commit_k=2` unless speed matters more than quality. 4 is the most we recommend.

## Errors you may see

| Message | Cause and fix |
|---|---|
| `Tokenizer of ... does not match the ... spec` | wrong checkpoint for the model name; check `repo_id` |
| `... window leaves N tokens for the document` | `gen_length` too long for the model; lower it |
| `A single sentence is longer than the model window allows` | split the text yourself, or use LLaDA (larger window) |
| `Privacy Filter Triton kernels failed` (warning) | handled: it falls back to PyTorch kernels |
| `ModuleNotFoundError: opf` | `pip install -e ".[filter]"`, or pass `spans=` and `detect=False` |

## Checking a change

```bash
pytest                      # CPU only, about 15 s; includes the paper's ε values to 0.06
```

The decoder is deterministic for a fixed seed, model revision and GPU type. To check a change to the mechanism, compare `Trajectory.events` before and after on the sample document with `seed=61000`.

## Layout

`dp_diffuse/pipeline.py` (high-level API), `decoder.py` (the loop), `projection.py` (token mixture), `selection.py` (exponential mechanism), `accountant.py` (ε), `redaction.py` (spans, filter), `models.py` (model specs and loading), `prompts.py`, `presets.py`, `cli.py`. Docs in `docs/`, runnable walkthroughs in `notebooks/`.
