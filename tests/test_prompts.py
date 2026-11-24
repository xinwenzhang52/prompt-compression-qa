import pytest

from pcqa.prompts import build_prompt, build_query, parse_answer


@pytest.mark.parametrize(
    "reply, expected",
    [
        ("B", "B"),
        (" c ", None),            # lowercase alone is not accepted as a clear answer
        ("B.", "B"),
        ("(D)", "D"),
        ("Answer: A", "A"),
        ("The answer is C.", "C"),
        ("the answer is (b)", "B"),
        ("C. Because the pilot left.", "C"),
        ("A possible reading is that he left.", None),
        ("I cannot tell.", None),
        ("", None),
    ],
)
def test_parse_answer(reply, expected):
    assert parse_answer(reply) == expected


def test_prompt_contains_passage_question_and_options(articles):
    question = articles[0].questions[0]
    prompt = build_prompt("THE PASSAGE", question)
    assert "THE PASSAGE" in prompt and question.text in prompt
    for letter, option in zip("ABCD", question.options):
        assert f"{letter}. {option}" in prompt


def test_query_with_and_without_options(articles):
    question = articles[0].questions[0]
    assert build_query(question, include_options=False) == question.text
    assert question.options[0] in build_query(question, include_options=True)
