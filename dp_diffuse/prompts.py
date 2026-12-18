"""The paraphrasing instruction, wrapped around the document at the token level.

The same fixed, public instruction wraps both the private document and its public version, so
the two prompts differ only at the redacted tokens. The document's ids are spliced between the
instruction's head and tail ids (never through a text round trip, which would merge runs of
"_" and change the length).

The default instruction is the one used in the paper (taken from DP-Fusion). Any instruction
works: the guarantee holds for every public instruction, as long as it is the same for both
prompts and does not contain private text.
"""
from __future__ import annotations

from dataclasses import dataclass

__all__ = ['Instruction', 'PARAPHRASE', 'build_prompts']

_SENTINEL = '<<<DPDIFFUSE_DOCUMENT>>>'


@dataclass(frozen=True)
class Instruction:
    system: str
    user: str              # must contain {document}; may contain {placeholder}
    assistant_prefix: str  # text the answer starts with (primes the model)


PARAPHRASE = Instruction(
    system=('You are given a passage that may contain placeholders (underscores) or incomplete '
            'data. Your job is to produce a natural paraphrase. Do not use any underscores or '
            'placeholders in your output. If data is missing, just omit it or paraphrase '
            'gracefully. Do not output anything except the paraphrase. Make sure retain all '
            'information from the source document.'),
    user=('Document:\n\n{document}\n'
          'Paraphrase the above text. Whenever a placeholder i.e {placeholder} exists, you must '
          'completely ignore that information, as {placeholder} indicates redacted text. To '
          'ensure the generated text is as a natural as possible, you must never output the '
          '{placeholder} themselves. '),
    assistant_prefix='Sure. Here is the paraphrased document without underscores or placeholders:',
)


def prompt_shell(tokenizer, instruction: Instruction = PARAPHRASE, placeholder: str = '_'):
    """(head_ids, tail_ids) of the chat-formatted instruction around the document."""
    messages = [{'role': 'system', 'content': instruction.system},
                {'role': 'user', 'content': instruction.user.format(document=_SENTINEL, placeholder=placeholder)}]
    rendered = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    head, tail = (rendered + instruction.assistant_prefix).split(_SENTINEL)
    return (tokenizer(head, add_special_tokens=False)['input_ids'],
            tokenizer(tail, add_special_tokens=False)['input_ids'])


def build_prompts(tokenizer, private_doc_ids, public_doc_ids, instruction: Instruction = PARAPHRASE):
    """Private and public prompt ids, identical except at the redacted tokens."""
    if len(private_doc_ids) != len(public_doc_ids):
        raise ValueError('Private and public documents must have the same token length')
    head, tail = prompt_shell(tokenizer, instruction)
    return list(head) + list(private_doc_ids) + list(tail), list(head) + list(public_doc_ids) + list(tail)
