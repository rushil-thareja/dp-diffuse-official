"""Token-level redaction keeps the layout; span utilities behave."""
import re

from dp_diffuse.redaction import RegexDetector, Span, mask_text, merge_spans, token_redact


class WordTokenizer:
    """Minimal fast-tokenizer stand-in: words and single characters, with offsets."""
    vocab = {'_': 1}

    def convert_tokens_to_ids(self, t):
        return self.vocab.setdefault(t, len(self.vocab) + 1)

    def __call__(self, text, return_offsets_mapping=False, add_special_tokens=False):
        spans = [(m.start(), m.end()) for m in re.finditer(r'\w+|\S', text)]
        ids = [self.convert_tokens_to_ids(text[a:b]) for a, b in spans]
        return {'input_ids': ids, 'offset_mapping': spans}


TEXT = 'Mr Henrik Hasslund lives in Copenhagen since 2006.'


def test_token_redact_same_length():
    spans = [Span(3, 18, 'person'), Span(28, 38, 'loc')]
    private, public, n = token_redact(TEXT, spans, WordTokenizer())
    assert len(private) == len(public) and n == 3
    assert sum(a != b for a, b in zip(private, public)) == 3 and public.count(1) == 3


def test_partial_overlap_redacts_whole_token():
    _, public, n = token_redact(TEXT, [Span(5, 7)], WordTokenizer())   # inside "Henrik"
    assert n == 1


def test_merge_and_mask():
    spans = merge_spans(TEXT, [Span(3, 9, 'a')], [Span(8, 18, 'b'), Span(45, 49, 'date')])
    assert [(s.start, s.end) for s in spans] == [(3, 18), (45, 49)] and spans[0].label == 'a+b'
    assert mask_text(TEXT, spans) == 'Mr [A+B] lives in Copenhagen since [DATE].'


def test_regex_detector():
    spans = RegexDetector({'year': r'\b\d{4}\b'})(TEXT)
    assert [(s.text, s.label) for s in spans] == [('2006', 'year')]
