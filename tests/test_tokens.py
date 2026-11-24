import pytest

from pcqa.tokens import RegexTokenizer, TiktokenTokenizer, get_tokenizer


class FakeEncoding:
    """Stands in for a tiktoken encoding: one token per whitespace-separated word."""

    def __init__(self):
        self.vocab: list[str] = []

    def encode(self, text, disallowed_special=()):
        ids = []
        for word in text.split():
            if word not in self.vocab:
                self.vocab.append(word)
            ids.append(self.vocab.index(word))
        return ids

    def decode(self, ids):
        return " ".join(self.vocab[i] for i in ids)


def test_regex_counts_words_and_punctuation():
    assert RegexTokenizer().count("Hello, world! It's fine.") == 9


@pytest.mark.parametrize("make", [RegexTokenizer, lambda: TiktokenTokenizer(encoding=FakeEncoding())])
def test_truncate_head_and_tail(make):
    tok = make()
    text = "one two three four five six"
    assert tok.truncate(text, 2, "head") == "one two"
    assert tok.truncate(text, 2, "tail") == "five six"
    assert tok.truncate(text, 99, "head") == text
    assert tok.truncate(text, 0, "head") == ""
    assert tok.count(tok.truncate(text, 4, "tail")) == 4
    with pytest.raises(ValueError):
        tok.truncate(text, 2, "middle")


def test_env_selects_tokenizer():
    assert get_tokenizer().name == "regex"  # set by the autouse fixture
