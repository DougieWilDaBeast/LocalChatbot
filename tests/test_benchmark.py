import re

import pytest

import benchmark


@pytest.mark.parametrize("reply, expected", [
    ("The capital of France is Paris.", []),
    ("It's Lyon.", ["unexpected answer"]),
    ("**Paris**", ["formatting would be read aloud"]),
    ("1. Paris", ["formatting would be read aloud"]),
    ("Paris " * 41, ["long (41 words)"]),
])
def test_problems(reply, expected):
    assert benchmark.problems(reply, r"\bParis\b", 40) == expected


def test_question_patterns_are_valid():
    for _, pattern, max_words in benchmark.QUESTIONS:
        re.compile(pattern)
        assert max_words > 0
