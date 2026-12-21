"""Unit tests for label transformation rules."""

from src.data_loader import normalize_aspect_raw, score_to_detection, score_to_sentiment


def test_zero_is_not_negative():
    assert score_to_detection(0) == 0
    assert score_to_sentiment(0) is None


def test_sentiment_bins():
    assert score_to_sentiment(1) == 0
    assert score_to_sentiment(4) == 0
    assert score_to_sentiment(5) == 1
    assert score_to_sentiment(6) == 2
    assert score_to_sentiment(10) == 2


def test_missing_dash():
    assert normalize_aspect_raw("-") is None
    assert normalize_aspect_raw("") is None
    assert score_to_detection(None) is None
    assert score_to_sentiment(None) is None


def test_mentioned_detection():
    for s in range(1, 11):
        assert score_to_detection(float(s)) == 1
