# Models

## Tested

| Name | Checkpoint | Revision | Window | Notes |
|---|---|---|---|---|
| `llada` | [GSAI-ML/LLaDA-8B-Instruct](https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct) | `08b83a6` | 4,096 | documents up to about 3,000 tokens in one piece |
| `dream` | [Dream-org/Dream-v0-Instruct-7B](https://huggingface.co/Dream-org/Dream-v0-Instruct-7B) | `05334cb` | 2,048 | documents up to about 1,000 tokens in one piece; end-of-text rules, see [how-it-works.md](how-it-works.md#dream) |

Both were used for the paper, at the revisions above, with PyTorch 2.7, transformers 4.52 and bfloat16 weights. They are loaded with `trust_remote_code=True`, because their architectures are not part of transformers. That runs code from the model repository. The revision pin means it is the code we ran.

## Local checkpoints

```bash
export DP_DIFFUSE_MODELS=/data/checkpoints     # contains LLaDA-8B-Instruct/ and Dream-v0-Instruct-7B/
```

Or for one model: `DPDiffuse.from_pretrained("llada", repo_id="/data/checkpoints/LLaDA-8B-Instruct")`, or `--model-path` on the command line.

## Memory and speed

Each step runs the model twice on the full sequence (prompt and canvas), without a KV cache. With the 7–8B models at bfloat16 this takes about 16 GB of GPU memory at peak. On one RTX PRO 6000 a step takes 0.15–0.25 s, and the full 896-token canvas at k = 2 takes about 100 s.

Committing more tokens per step (`commit_k=`) divides the number of steps and the time, and lowers ε. In the paper's measurements quality holds at k = 2 and degrades beyond 4:

<p align="center"><img src="../assets/paper/commit_size.svg" alt="Time per token against k; utility and attack success at k = 2 compared with DP-Fusion" width="100%"></p>

`forward="fast"` (the default for LLaDA and Dream) runs the model's layers directly and applies the output head only to the rows a step reads. It gives the same logits as the model's own forward pass, bit for bit, in less memory. `forward="full"` calls the model's own `forward`.

## Long documents

A document longer than the window allows is split at paragraph or sentence boundaries that do not fall inside a span. Each part is paraphrased as its own release, and `Result.epsilon` is their composition. A three-part document at `balanced` has ε ≈ 2,372 instead of 799. Prefer LLaDA for long documents, or a shorter canvas if the parts are short.

## Adding a model

A masked diffusion model needs one `ModelSpec`:

```python
from dp_diffuse import ModelSpec, register_model, DPDiffuse

register_model(ModelSpec(
    name="my-dllm",
    repo_id="org/my-dllm",           # Hub id or local folder
    family="generic",                # 'llada' or 'dream' reuse the fast forward of that architecture
    mask_id=...,                     # id of the mask token
    mask_token="...",                # its string, checked against the tokenizer
    eos_id=...,                      # end-of-text id, checked against the tokenizer
    context=4096,                    # longest sequence the model handles
    shift_logits=False,              # True if position i is predicted at row i - 1 (models adapted from an AR LM)
    full_attention_arg=False,        # True if forward needs an explicit full attention mask
    eos_rules=False,                 # Dream's end-of-text rules; also switches ε to Proposition 1
))
dp = DPDiffuse.from_pretrained("my-dllm")
```

Then check three things before trusting the outputs:

1. `dp.paraphrase(text, preset="public")` writes a sensible paraphrase. If it does not, the prompt format or `shift_logits` is likely wrong.
2. The output does not stop after a few words. If it does, try `eos_rules=True`.
3. `forward="full"` and `forward="fast"` agree, if you set a family.

The certificate does not depend on the model, so any model that runs gives a valid ε. Whether its text is useful is another matter: models that are weak at following instructions write poor paraphrases at every budget.

## The instruction

`prompts.PARAPHRASE` is the instruction from the paper. To change the task, for example to summarise instead of paraphrase, pass your own:

```python
from dp_diffuse import Instruction, DPDiffuse
summary = Instruction(system="You are a careful assistant.",
                      user="Summarise the following document in five sentences:\n\n{document}",
                      assistant_prefix="")
dp = DPDiffuse(DPDiffuse.from_pretrained("llada").lm, instruction=summary)
```

The guarantee holds for any instruction, as long as it does not itself contain private text.
