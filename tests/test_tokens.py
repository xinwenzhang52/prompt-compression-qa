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


class ByteEncoding:
    """One token per UTF-8 byte: the hardest case for cutting inside a character."""

    def encode(self, text, disallowed_special=()):
        return list(text.encode("utf-8"))

    def decode(self, ids):
        return bytes(ids).decode("utf-8", errors="replace")


@pytest.mark.parametrize("make", [RegexTokenizer, lambda: TiktokenTokenizer(encoding=ByteEncoding())])
@pytest.mark.parametrize("size", [1, 3, 7, 1000])
def test_split_pieces_join_back_to_the_text(make, size):
    tok = make()
    text = "  The caf\u00e9 \u2014 \u201cquoted\u201d \u2014 opens at 9. Then it closes.\n\n Next paragraph\u2019s start. "
    pieces = tok.split(text, size)
    assert "".join(pieces) == text
    assert all(pieces)
    assert "\ufffd" not in "".join(pieces)
    if size == 1000:
        assert pieces == [text]


def test_split_respects_the_chunk_size(tokenizer):
    pieces = tokenizer.split("a b c d e f g h i j", 4)
    assert [tokenizer.count(p) for p in pieces] == [4, 4, 2]
    with pytest.raises(ValueError):
        tokenizer.split("a b", 0)


def test_truncate_never_leaves_half_a_character():
    tok = TiktokenTokenizer(encoding=ByteEncoding())
    text = "caf\u00e9 \u2014 bar"          # \u00e9 is 2 bytes, \u2014 is 3 bytes
    for n in range(1, len(text.encode("utf-8"))):
        assert "\ufffd" not in tok.truncate(text, n, "head")
        assert "\ufffd" not in tok.truncate(text, n, "tail")
        assert text.startswith(tok.truncate(text, n, "head"))
        assert text.endswith(tok.truncate(text, n, "tail"))
