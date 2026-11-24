import pytest

from pcqa.compressors.retrieval import (
    GAP, bm25_scores, cosine_scores, fixed_chunks, paragraph_spans, select_chunks, sentence_chunks, sentence_spans,
)

STORY = (
    "TITLE OF THE STORY\n\n\n"
    " The ship left the harbor at dawn. Captain Reyes watched the\n fog roll in. Nobody spoke.\n\n\n"
    " “Where is the map?” asked Dr. Lee. “I left it with J. R. Morgan, etc. and the others.”\n\n\n"
    " The reactor failed on the third day. Mr. Okafor repaired the coolant pump with a spare valve. "
    "It held for a week! Then the valve cracked again.\n\n\n"
    " They reached the island at night."
)


def texts(text, spans):
    return [text[a:b] for a, b in spans]


def test_paragraphs_are_split_on_blank_lines():
    paragraphs = texts(STORY, paragraph_spans(STORY))
    assert paragraphs[0] == "TITLE OF THE STORY"
    assert paragraphs[1].startswith("The ship left") and paragraphs[1].endswith("Nobody spoke.")
    assert len(paragraphs) == 5
    assert all(p == p.strip() for p in paragraphs)


def test_sentences_respect_titles_initials_and_lowercase_continuations():
    start = STORY.index("“Where")
    end = STORY.index("The reactor")
    sentences = texts(STORY, sentence_spans(STORY, start, end))
    assert sentences == [
        "“Where is the map?” asked Dr. Lee.",
        "“I left it with J. R. Morgan, etc. and the others.”",
    ]


def test_sentence_chunks_never_cut_a_sentence(tokenizer):
    chunks = texts(STORY, sentence_chunks(STORY, tokenizer, chunk_tokens=14))
    # Every chunk ends at the end of a sentence or paragraph, never mid-sentence.
    assert all(c[-1] in ".!?”Y" for c in chunks)
    assert "Mr. Okafor repaired the coolant pump with a spare valve." in chunks
    # The long paragraph was split into sentences; each sentence is whole in some chunk.
    for sentence in ("The reactor failed on the third day.", "It held for a week!", "Then the valve cracked again."):
        assert any(sentence in c for c in chunks)
    # Nothing is lost: all words of the story are in the chunks, in order.
    assert " ".join(" ".join(chunks).split()) == " ".join(STORY.split())


def test_sentence_chunks_pack_short_paragraphs_together(tokenizer):
    chunks = texts(STORY, sentence_chunks(STORY, tokenizer, chunk_tokens=1000))
    assert len(chunks) == 1 and chunks[0] == STORY.strip()


def test_a_sentence_longer_than_the_limit_stays_whole(tokenizer):
    long_sentence = "This single sentence has many more words than the tiny limit allows for one chunk."
    chunks = texts(long_sentence, sentence_chunks(long_sentence, tokenizer, chunk_tokens=5))
    assert chunks == [long_sentence]


def test_fixed_chunks_have_equal_size_and_can_cut_sentences(tokenizer):
    spans = fixed_chunks(STORY, tokenizer, chunk_tokens=10)
    chunks = texts(STORY, spans)
    assert [tokenizer.count(c) for c in chunks[:-1]] == [10] * (len(chunks) - 1)
    assert any(c[-1] not in ".!?”" for c in chunks[:-1])  # at least one cut is mid-sentence
    # Nothing is lost. (Compare without whitespace: a cut can fall right before a period.)
    assert "".join("".join(chunks).split()) == "".join(STORY.split())


def test_bm25_ranks_the_matching_chunk_first():
    docs = ["the ship left the harbor", "the reactor failed and the pump broke", "the island at night"]
    scores = bm25_scores("What failed in the reactor?", docs)
    assert scores.index(max(scores)) == 1
    assert scores[1] > 3 * max(scores[0], scores[2])   # the others share only "the" with the question
    assert bm25_scores("anything", []) == []


def test_bm25_common_words_count_for_little():
    docs = ["the cat sat", "the dog ran", "the bird flew"]
    scores = bm25_scores("the dog", docs)
    assert scores[1] > 5 * scores[0] > 0          # "the" is in every chunk, "dog" in one


def test_bm25_prefers_more_matches_and_shorter_chunks():
    more, fewer = bm25_scores("pump", ["pump pump x y", "pump x y z"])
    assert more > fewer
    scores = bm25_scores("pump", ["pump a", "pump a b c d e f g", "other words here"])
    assert scores[0] > scores[1] > scores[2] == 0


def test_cosine_scores():
    scores = cosine_scores([1, 0], [[2, 0], [0, 3], [1, 1], [0, 0]])
    assert scores[0] == pytest.approx(1.0) and scores[1] == pytest.approx(0.0)
    assert scores[2] == pytest.approx(2 ** -0.5) and scores[3] == 0.0


def test_selection_keeps_best_chunks_in_article_order(tokenizer):
    text = "aa aa aa. bb bb bb. cc cc cc. dd dd dd. ee ee ee."
    chunks = [(i * 10, i * 10 + 9) for i in range(5)]           # one sentence (4 tokens) per chunk
    kept, chosen = select_chunks(text, chunks, [0.1, 0.9, 0.0, 0.8, 0.5], target_tokens=14, tokenizer=tokenizer)
    assert chosen == [1, 3]                                      # the two best that fit (4 + 2 slack each)
    assert kept == "bb bb bb." + GAP + "dd dd dd."               # article order, gap between non-neighbors


def test_selection_keeps_the_text_between_neighbors(tokenizer):
    text = "aa aa aa. bb bb bb. cc cc cc."
    chunks = [(0, 9), (10, 19), (20, 29)]
    kept, chosen = select_chunks(text, chunks, [0.9, 0.8, 0.0], target_tokens=12, tokenizer=tokenizer)
    assert chosen == [0, 1] and kept == "aa aa aa. bb bb bb."


def test_selection_fills_from_the_start_when_nothing_matches(tokenizer):
    text = "aa aa aa. bb bb bb. cc cc cc."
    chunks = [(0, 9), (10, 19), (20, 29)]
    kept, chosen = select_chunks(text, chunks, [0.0, 0.0, 0.0], target_tokens=12, tokenizer=tokenizer)
    assert chosen == [0, 1]


def test_selection_skips_a_chunk_that_does_not_fit_and_tries_smaller_ones(tokenizer):
    text = "big big big big big big big big. s s. t t."
    chunks = [(0, 32), (33, 37), (38, 42)]
    kept, chosen = select_chunks(text, chunks, [0.9, 0.5, 0.4], target_tokens=10, tokenizer=tokenizer)
    assert chosen == [1, 2]                                      # the best chunk (9 tokens + slack) does not fit


def test_selection_never_exceeds_the_budget_and_never_returns_nothing(tokenizer):
    text = "one two three four five six seven eight nine ten."
    kept, chosen = select_chunks(text, [(0, len(text))], [1.0], target_tokens=3, tokenizer=tokenizer)
    assert chosen == [] and kept == "one two three"


@pytest.mark.parametrize("name", ["bm25", "bm25_fixed", "embedding", "embedding_fixed"])
def test_methods_find_the_relevant_passage(name, make_compressor):
    filler = " ".join(f"Sentence {k} talks about weather and travel plans in general." for k in range(60))
    needle = "The stolen painting was hidden inside the lighthouse cellar."
    document = filler[: len(filler) // 2] + "\n\n " + needle + "\n\n " + filler[len(filler) // 2 :]
    compressor = make_compressor(name, chunk_tokens=24)
    result = compressor.compress(document, "Where was the stolen painting hidden?", 0.25)

    assert "lighthouse cellar" in result.text
    assert result.output_tokens <= result.target_tokens
    assert result.output_tokens >= 0.75 * result.target_tokens       # the budget is mostly used
    assert result.meta["chunking"] == ("fixed" if name.endswith("_fixed") else "sentence")
    assert result.meta["chunk_tokens"] == 24 and result.meta["n_selected"] >= 1
    assert result.meta["scorer"] == name.split("_")[0]


def test_sentence_aligned_output_has_only_whole_sentences(make_compressor, articles):
    document = articles[0].text                                      # "Sentence k of story 100 tells a small fact."
    result = make_compressor("bm25", chunk_tokens=30).compress(document, "What does sentence 7 tell?", 0.25)
    for piece in result.text.split(GAP):
        assert piece.startswith("Sentence") and piece.endswith("fact.")


def test_embedding_reports_a_missing_package_clearly(monkeypatch):
    import builtins

    from pcqa.compressors import get_compressor

    real_import = builtins.__import__

    def no_st(name, *args, **kwargs):
        if name == "sentence_transformers":
            raise ImportError("not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_st)
    with pytest.raises(ImportError, match="pip install sentence-transformers"):
        get_compressor("embedding").compress("Some text. More text.", "q", 0.5)
