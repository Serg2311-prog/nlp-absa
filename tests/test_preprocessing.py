"""Preprocessing tests: negation retention and variant outputs."""

from src.preprocessing import preprocess_p0, preprocess_p1, preprocess_p3, preprocess_p4


def test_p0_whitespace():
    assert preprocess_p0("  a   b  ") == "a b"


def test_p1_lower_and_url():
    out = preprocess_p1("Привет HTTP://Example.com Текст")
    assert "http" not in out.lower() or "<url>" in out
    assert "привет" in out


def test_p3_keeps_negations():
    out = preprocess_p3("Еда не вкусная и без соли никогда")
    tokens = set(out.split())
    assert "не" in tokens
    assert "без" in tokens
    assert "никогда" in tokens


def test_p4_marks_negation():
    out = preprocess_p4("Не рекомендую это место")
    assert "NOT_" in out or "не" in out.split()
