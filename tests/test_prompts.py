import pytest

from pcqa.prompts import PROMPTS, build_prompt, build_query, parse_answer, parse_unsure, system_prompt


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


@pytest.mark.parametrize(
    "reply, letter, unsure",
    [
        ("B", "B", False),
        ("B?", "B", True),
        ("(B)?", "B", True),
        ("B ?", "B", True),
        ("Answer: C?", "C", True),
        ("The answer is D.", "D", False),
        ("B? The passage does not say.", "B", True),
        ("I can't determine this from the passage.", None, False),
        ("?", None, False),
    ],
)
def test_forced_choice_replies(reply, letter, unsure):
    assert parse_answer(reply) == letter
    assert parse_unsure(reply) is unsure


def test_prompt_versions(articles):
    question = articles[0].questions[0]
    assert set(PROMPTS) == {"v1", "v2", "v3"}
    # v3 is the strict version for the no-passage baseline: it says when there is no passage.
    assert "No passage is provided" in build_prompt("", question, "v3")
    assert "No passage is provided" not in build_prompt("", question, "v2")
    assert "No passage is provided" not in build_prompt("Some text.", question, "v3")
    assert "invalid" in system_prompt("v3")
    assert "question mark" in system_prompt("v2") and "question mark" not in system_prompt("v1")
    assert "question mark" in build_prompt("P", question, "v2")
    assert build_prompt("P", question, "v1").endswith("Answer with a single letter (A, B, C, or D).")
    with pytest.raises(KeyError):
        build_prompt("P", question, "v9")
