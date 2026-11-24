import pytest

from pcqa.data import load_quality, select_questions


def test_duplicate_lines_are_merged(articles):
    assert [a.article_id for a in articles] == ["100", "200", "300"]
    assert all(len(a.questions) == 5 for a in articles)
    ids = [q.question_id for a in articles for q in a.questions]
    assert len(ids) == len(set(ids)) == 15


def test_gold_label_and_difficulty(articles):
    by_id = {q.question_id: q for q in articles[0].questions}
    # The fixture sets gold_label = (i % 4) + 1 and difficult = i % 2.
    assert by_id["100_SETA_1"].gold == "B" and by_id["100_SETA_1"].is_hard
    assert by_id["100_SETA_2"].gold == "C" and not by_id["100_SETA_2"].is_hard
    assert by_id["100_SETA_3"].gold == "D"
    assert by_id["100_SETA_1"].text == "What happens in part 1 of story 100?"  # stripped
    assert len(by_id["100_SETA_1"].options) == 4


def test_missing_file_explains_what_to_do(tmp_path):
    with pytest.raises(FileNotFoundError, match="data/README.md"):
        load_quality("dev", tmp_path)


def test_select_questions(articles):
    pairs = select_questions(articles, ["200_SETB_2", "100_SETA_1"])
    assert sorted(q.question_id for _, q in pairs) == ["100_SETA_1", "200_SETB_2"]
    assert all(a.article_id == q.article_id for a, q in pairs)
    assert len(select_questions(articles, None)) == 15
    with pytest.raises(KeyError):
        select_questions(articles, ["nope"])
