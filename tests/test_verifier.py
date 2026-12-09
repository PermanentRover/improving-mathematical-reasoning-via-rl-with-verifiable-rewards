from math_posttraining.verifier import extract_answer, is_correct, normalize_number


def test_numeric_equivalence():
    assert is_correct("Final answer: -1/2", "#### -0.5")
    assert is_correct("Final answer: 1,200", "#### 1200")
    assert is_correct("Final answer: 0.25", "#### 1/4")
    assert is_correct("Final answer: <-1/2>.", "#### -0.5")


def test_missing_and_wrong():
    assert not is_correct("I think 42", "#### 42")
    assert not is_correct("Final answer: 41", "#### 42")
    assert not is_correct("", "#### 42")
    assert normalize_number("1/0") is None


def test_last_explicit_marker_and_no_eval():
    assert extract_answer("Final answer: 1\nFinal answer: 2") == "2"
    assert not is_correct("Final answer: __import__('os').system('x')", "#### 0")


def test_malformed_or_partial_expression():
    for text in ("Final answer: 1+2", "Final answer: <1+2>", r"\boxed{1+2}", "Final answer: 1,20",
                 "Final answer: 1\nFinal answer: unknown"):
        assert not is_correct(text, "#### 1")
