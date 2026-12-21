"""Independent baselines: Majority Class and Rule-Based (train-only knowledge)."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from sklearn.dummy import DummyClassifier


# Aspect keyword lexicons built from domain knowledge (not from test labels).
ASPECT_KEYWORDS: dict[str, list[str]] = {
    "general": [
        "ресторан",
        "заведение",
        "место",
        "посетил",
        "посещение",
        "рекомендую",
        "советую",
        "впечатление",
        "в целом",
        "вобщем",
        "в общем",
        "заведение",
        "кафе",
    ],
    "food": [
        "еда",
        "блюдо",
        "блюда",
        "вкус",
        "вкусно",
        "меню",
        "кухня",
        "суп",
        "салат",
        "мясо",
        "рыба",
        "десерт",
        "напиток",
        "кофе",
        "чай",
        "пицца",
        "паста",
        "порция",
        "приготов",
        "свеж",
        "пересолен",
        "недоготов",
    ],
    "interior": [
        "интерьер",
        "атмосфер",
        "обстановк",
        "уют",
        "дизайн",
        "музык",
        "свет",
        "освещен",
        "вид из",
        "зал",
        "мебел",
        "декор",
        "шумн",
        "тихо",
        "пространство",
        "стиль",
    ],
    "service": [
        "сервис",
        "обслуживан",
        "официант",
        "персонал",
        "администратор",
        "ждал",
        "ожидан",
        "вежлив",
        "хам",
        "забыл",
        "принесли",
        "заказ",
        "счет",
        "вниман",
        "быстро принесли",
        "долго ждал",
    ],
}

POS_WORDS = [
    "вкусн",
    "отличн",
    "прекрасн",
    "замечательн",
    "хорош",
    "лучш",
    "рекоменд",
    "довольн",
    "приятн",
    "уютн",
    "вежлив",
    "быстр",
    "свеж",
    "чист",
    "супер",
    "огонь",
    "классн",
    "замечат",
]

NEG_WORDS = [
    "ужас",
    "плох",
    "отвратительн",
    "медленн",
    "хам",
    "грязн",
    "холодн",
    "пересолен",
    "недоготов",
    "разочар",
    "дорог",
    "шумн",
    "груб",
    "забыл",
    "не рекоменд",
    "больше не",
    "никуда",
]


@dataclass
class MajorityBaseline:
    majority_class: int

    def fit(self, y: np.ndarray) -> "MajorityBaseline":
        y = np.asarray(y)
        y = y[~np.isnan(y.astype(float))] if y.dtype.kind == "f" else y
        counts = Counter(int(v) for v in y)
        self.majority_class = counts.most_common(1)[0][0]
        return self

    def predict(self, n: int) -> np.ndarray:
        return np.full(n, self.majority_class, dtype=np.int64)


def fit_majority(y_train: Iterable[int]) -> MajorityBaseline:
    return MajorityBaseline(majority_class=0).fit(np.asarray(list(y_train)))


def fit_stratified_dummy(y_train: np.ndarray, random_state: int = 42) -> DummyClassifier:
    clf = DummyClassifier(strategy="stratified", random_state=random_state)
    clf.fit(np.zeros((len(y_train), 1)), y_train)
    return clf


def _count_hits(text: str, stems: list[str]) -> int:
    t = text.lower()
    return sum(1 for s in stems if s in t)


def _has_negation_near(text: str, stem: str, window: int = 25) -> bool:
    t = text.lower()
    idx = t.find(stem)
    if idx < 0:
        return False
    left = max(0, idx - window)
    chunk = t[left:idx]
    return any(neg in chunk for neg in (" не ", " нет ", " ни ", " без ", "никогда"))


def rule_detect_aspect(text: str, aspect: str) -> int:
    keys = ASPECT_KEYWORDS.get(aspect, [])
    return 1 if _count_hits(text, keys) > 0 else 0


def rule_sentiment(text: str, aspect: str) -> int:
    """
    Simple polarity: count pos/neg cues; flip if negation nearby.
    Returns 0/1/2. Default to neutral when weak signal.
    """
    t = " " + text.lower() + " "
    pos = 0
    neg = 0
    for w in POS_WORDS:
        if w in t:
            if _has_negation_near(t, w):
                neg += 1
            else:
                pos += 1
    for w in NEG_WORDS:
        if w in t:
            if _has_negation_near(t, w):
                pos += 1
            else:
                neg += 1
    # Aspect-conditioned mild prior: require some aspect cue or global tone
    if pos == 0 and neg == 0:
        return 1
    if pos > neg:
        return 2
    if neg > pos:
        return 0
    return 1


def rule_predict_detection(texts: list[str], aspect: str) -> np.ndarray:
    return np.asarray([rule_detect_aspect(t, aspect) for t in texts], dtype=np.int64)


def rule_predict_sentiment(texts: list[str], aspect: str) -> np.ndarray:
    return np.asarray([rule_sentiment(t, aspect) for t in texts], dtype=np.int64)
