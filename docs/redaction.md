# Redaction

The guarantee protects the spans you mark, and nothing else. Choosing them is the most important decision you make with this package.

## Three ways to get spans

```python
from dp_diffuse import DPDiffuse, PrivacyFilter, RegexDetector, Span, merge_spans

dp.paraphrase(text)                                   # the OpenAI Privacy Filter finds them
dp.paraphrase(text, spans=my_spans)                   # exactly yours, no filter
dp.paraphrase(text, spans=my_spans, detect=True)      # yours and the filter's
```

A span is a character range with a label: `Span(start, end, label)`, `end` exclusive. As JSON, which the command line and the batch script read, it is `{"start": 252, "end": 270, "label": "person"}`.

Any function from text to a list of spans can act as the detector, so another PII model or your own policy works as well as the built-in filter: `DPDiffuse.from_pretrained("llada", redactor=my_function)`. DP-Diffuse assumes the defender knows exactly which tokens are private; it protects the spans it is given and nothing else.

## The OpenAI Privacy Filter

[openai/privacy-filter](https://github.com/openai/privacy-filter) is a local token classifier, installed with `pip install -e ".[filter]"`. On first use it downloads its checkpoint (about 3 GB) to `~/.opf`. It finds eight kinds of span:

`private_person`, `private_address`, `private_email`, `private_phone`, `private_url`, `private_date`, `account_number`, `secret`

```python
pf = PrivacyFilter(device="cuda")                     # or "cpu": about 40 s for a 4,000-character document
pf = PrivacyFilter(labels=["private_person", "private_email"])
spans = pf(text)
```

Some GPUs are newer than the Triton version a PyTorch install ships with, and the filter's Triton kernels then fail to compile. `PrivacyFilter` then switches to the filter's plain PyTorch kernels and warns once. Pass `moe_triton=False` to skip the attempt.

## It is not enough on its own

The filter looks for direct identifiers. On the sample judgment it finds the three people. The annotators of the dataset marked 46 spans: 18 dates, 4 places, organisations, nationalities, a case number and 8 amounts. Each of those can identify a person in combination with the rest.

Add rules for what identifies people in your documents:

```python
rules = RegexDetector({
    "case_number": r"\b\d{3,6}/\d{2}\b",
    "date": r"\b\d{1,2} (January|February|March|April|May|June|July|August|September|October|November|December) \d{4}\b",
    "money": r"\b(EUR|USD|DKK)\s?[\d,.]+",
})(text)
spans = merge_spans(text, pf(text), rules)
```

`merge_spans` joins spans that overlap or touch, and joins their labels with `+` (`date+year`).

`notebooks/02_redaction.ipynb` compares the filter, the rules and the annotations on the sample.

## From characters to tokens

Redaction happens on model tokens (`token_redact`). Every token that overlaps a span, even by one character, is replaced by the token for `_`. This is why the private and public prompts always have the same length, which the mechanism needs. It also means a span can hide a little more than its characters: `Hasslund's` loses the `'s` if the tokenizer joins them.

`Result.redacted_text` shows the spans as `[LABEL]` for people to read. The model never sees that version.

## Over-redacting

Redacting more costs utility, not privacy. A redacted detail that the paraphrase needs can still come through the mixture, within the budget, and the `public` preset shows what the text looks like without any of it. When unsure whether something is private, redact it.
